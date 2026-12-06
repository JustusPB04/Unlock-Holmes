#!/usr/bin/env python3
"""Read-only geometric audit of two existing trajectory stages.

Reports aggregate geometric distortion, coverage and gaps. Does not create
points, interpolate missing values, classify gestures, or infer grid nodes.
Python 3.9+, standard library only.
"""
import argparse
import bisect
import csv
import math
from pathlib import Path
from collections import defaultdict
from statistics import mean, median


def read_points(path, *, simplified=False):
    points = {}
    all_frames = set()
    invalid = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        required = {"frame", "u", "v"} | ({"run"} if simplified else set())
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: missing columns {required - set(rows.fieldnames or [])}")
        for row in rows:
            frame = int(row["frame"])
            if frame in all_frames:
                raise ValueError(f"{path}: duplicate frame {frame}")
            all_frames.add(frame)
            try:
                uv = float(row["u"]), float(row["v"])
            except (ValueError, TypeError):
                uv = (math.nan, math.nan)
            if not all(math.isfinite(x) for x in uv) or (
                not simplified and row.get("status", "ok").strip().lower() != "ok"
            ):
                invalid.add(frame)
                continue
            points[frame] = (uv, row["run"].strip() if simplified else "")
    if simplified and invalid:
        raise ValueError(f"{path}: invalid simplified point(s)")
    return points, all_frames


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    den = dx*dx + dy*dy
    t = 0.0 if den == 0 else max(0.0, min(1.0, (
        (p[0]-a[0])*dx + (p[1]-a[1])*dy) / den))
    return distance(p, (a[0]+t*dx, a[1]+t*dy))


def gap_lengths(all_frames, valid):
    if not all_frames:
        return []
    gaps, n = [], 0
    for frame in range(min(all_frames), max(all_frames)+1):
        if frame in valid:
            if n:
                gaps.append(n)
                n = 0
        else:
            n += 1
    if n:
        gaps.append(n)
    return gaps


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    pos = (len(s)-1)*q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi]-s[lo])*(pos-lo)


def audit(raw, all_frames, reduced):
    runs = defaultdict(list)
    for frame, (uv, run) in sorted(reduced.items()):
        runs[run].append((frame, uv))
    intervals = sorted((r[0][0], r[-1][0], r) for r in runs.values())
    for i in range(1, len(intervals)):
        if intervals[i-1][1] >= intervals[i][0]:
            raise ValueError("Simplified runs must not overlap")
    covered = set()
    deviations = []
    comparable_raw_length = comparable_reduced_length = 0.0
    for start, end, run in intervals:
        frames = [f for f, _ in run]
        for f, (uv, _) in raw.items():
            if not start <= f <= end:
                continue
            covered.add(f)
            if len(run) == 1:
                deviations.append(distance(uv, run[0][1]))
            else:
                i = min(len(run)-2, max(0, bisect.bisect_right(frames, f)-1))
                deviations.append(point_segment_distance(uv, run[i][1], run[i+1][1]))
        # Only compare length on complete segments: never bridge a lost frame.
        for (a, auv), (b, buv) in zip(run, run[1:]):
            if all(f in raw for f in range(a, b+1)):
                comparable_raw_length += sum(distance(raw[f][0], raw[f+1][0])
                                             for f in range(a,b))
                comparable_reduced_length += distance(auv,buv)
    paired = [distance(raw[f][0], uv) for f,(uv,_) in reduced.items() if f in raw]
    gaps = gap_lengths(all_frames, raw)
    total = max(all_frames)-min(all_frames)+1 if all_frames else 0
    return {
        "total_frames": total,
        "raw_valid": len(raw),
        "raw_valid_pct": 100*len(raw)/total if total else None,
        "missing_frames": total-len(raw),
        "gap_count": len(gaps),
        "longest_gap": max(gaps, default=0),
        "simplified_points": len(reduced),
        "simplified_runs": len(runs),
        "covered_valid_frames": len(covered),
        "covered_valid_pct": 100*len(covered)/len(raw) if raw else None,
        "mean_segment_deviation": mean(deviations) if deviations else None,
        "median_segment_deviation": median(deviations) if deviations else None,
        "p95_segment_deviation": percentile(deviations, .95),
        "max_segment_deviation": max(deviations, default=None),
        "paired_point_count": len(paired),
        "mean_paired_point_shift": mean(paired) if paired else None,
        "complete_segment_raw_length": comparable_raw_length,
        "complete_segment_simplified_length": comparable_reduced_length,
        "complete_segment_length_ratio": (comparable_reduced_length/comparable_raw_length
                                          if comparable_raw_length else None),
    }


def self_test():
    raw={i: ((float(i),0.), "") for i in range(5)}
    reduced={0: ((0.,0.),"1"),4: ((4.,0.),"1")}
    a=audit(raw,set(raw),reduced)
    assert a["mean_segment_deviation"] == 0 and a["complete_segment_length_ratio"] == 1
    raw[2]=((2.,1.),"")
    assert audit(raw,set(raw),reduced)["max_segment_deviation"] == 1
    del raw[2]
    a=audit(raw,set(range(5)),reduced)
    assert a["missing_frames"] == 1 and a["longest_gap"] == 1
    assert a["complete_segment_length_ratio"] is None
    a=audit(raw,set(range(5)),{0: ((0.,0.),"a"), 4: ((4.,0.),"b")})
    assert a["covered_valid_frames"] == 2 and a["simplified_runs"] == 2
    print("Self-test passed (4 synthetic cases).")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--ids",nargs="+",help="Optional result directory IDs")
    parser.add_argument("--before-dir",default="step4_preview_v4")
    parser.add_argument("--after-dir",default="step5_preview_v4_calibrated")
    parser.add_argument("--out",type=Path,default=Path("results/step5_shape_eval.csv"))
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.results.is_dir():
        parser.error(f"Results directory not found: {args.results}")
    ids=args.ids or sorted(p.name for p in args.results.iterdir() if p.is_dir()
                          and (p/args.before_dir/"screen_trajectory.csv").is_file())
    rows=[]
    for ident in ids:
        before=args.results/ident/args.before_dir/"screen_trajectory.csv"
        after=args.results/ident/args.after_dir/"turning_points.csv"
        try:
            raw, all_frames=read_points(before)
            reduced, _=read_points(after,simplified=True)
            result=audit(raw,all_frames,reduced)
            row={"id":ident,"status":"ok","note":"",**result}
            fmt=lambda n: "N/A" if n is None else f"{n:.6f}"
            print(f"{ident}: coverage={fmt(result['raw_valid_pct'])}% "
                  f"P95 deviation={fmt(result['p95_segment_deviation'])} "
                  f"longest gap={result['longest_gap']}")
        except (OSError, ValueError, KeyError) as exc:
            row={"id":ident,"status":"error","note":str(exc)}
            print(f"{ident}: {exc}")
        rows.append(row)
    if not rows:
        parser.error("No matching input directories.")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}. Choose a new --out.")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with args.out.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: round(v,8) if isinstance(v,float) else v
                         for k,v in r.items()} for r in rows)
    print(f"Audit saved: {args.out} ({sum(r['status']=='ok' for r in rows)}/{len(rows)} successful)")
    print("Deviations are in normalized coordinate units, not accuracy against ground truth.")

if __name__=="__main__":
    main()
