#!/usr/bin/env python3
"""Standalone geometry benchmark using non-authentication synthetic curves.

No input videos, credentials, grid nodes, or pattern inference.
Python 3.9+; matplotlib optional (for the overview PNG).
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean

N = 180

def fixtures():
    # Open, continuous freehand shapes unrelated to any authentication grid.
    ts = [i / (N - 1) for i in range(N)]
    return {
        "ellipse_arc": [(0.5+0.29*math.cos(1.65*math.pi*t),
                         0.5+0.22*math.sin(1.65*math.pi*t)) for t in ts],
        "sine_wave": [(0.12+0.76*t, 0.5+0.15*math.sin(4*math.pi*t)) for t in ts],
        "spiral": [(0.5+(0.025+0.3*t)*math.cos(4.5*math.pi*t),
                    0.5+(0.025+0.3*t)*math.sin(4.5*math.pi*t)) for t in ts],
    }

CASES = {
    "A_clean": "Unmodified reference",
    "B_translation": "Fixed translation",
    "C_scale": "Vertical compression",
    "D_noise": "Independent Gaussian coordinate noise",
    "E_missing": "Known missing interval",
    "F_simplification": "RDP fixed epsilon (0.012)",
}

def distance(a,b):
    return math.hypot(a[0]-b[0],a[1]-b[1])

def segment_distance(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    den=dx*dx+dy*dy
    t=0.0 if not den else min(1.0,max(0.0,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/den))
    return distance(p,(a[0]+t*dx,a[1]+t*dy))

def rdp(points,epsilon):
    # Generic polyline simplification retaining original sample indices.
    keep={0,len(points)-1}
    stack=[(0,len(points)-1)]
    while stack:
        a,b=stack.pop()
        if b<=a+1:
            continue
        far=max(range(a+1,b),key=lambda i:segment_distance(points[i],points[a],points[b]))
        if segment_distance(points[far],points[a],points[b]) > epsilon:
            keep.add(far)
            stack.extend([(a,far),(far,b)])
    return sorted(keep)

def scenario(ref,case,rng):
    out=list(ref)
    if case=="B_translation":
        out=[(x+0.08,y-0.06) for x,y in ref]
    elif case=="C_scale":
        out=[(x,0.5+0.6*(y-0.5)) for x,y in ref]
    elif case=="D_noise":
        out=[(x+rng.gauss(0,0.004),y+rng.gauss(0,0.004)) for x,y in ref]
    elif case=="E_missing":
        out=[None if 65<=i<85 else p for i,p in enumerate(ref)]
    indices=rdp(out,0.012) if case=="F_simplification" else [i for i,p in enumerate(out) if p is not None]
    return out,indices

def pctile(values,q):
    if not values:
        return None
    s=sorted(values); pos=(len(s)-1)*q
    a,b=math.floor(pos),math.ceil(pos)
    return s[a]+(s[b]-s[a])*(pos-a)

def evaluate(ref,obs,indices,case):
    valid=[i for i,p in enumerate(obs) if p is not None]
    paired_errors=[distance(ref[i],obs[i]) for i in valid]
    valid_set=set(valid)
    pairs=[(i,i+1) for i in valid if i+1 in valid_set]
    ref_length=sum(distance(ref[a],ref[b]) for a,b in pairs)
    obs_length=sum(distance(obs[a],obs[b]) for a,b in pairs)
    angle_errors=[]
    for a,b in pairs:
        u=(ref[b][0]-ref[a][0],ref[b][1]-ref[a][1])
        v=(obs[b][0]-obs[a][0],obs[b][1]-obs[a][1])
        norm=math.hypot(*u)*math.hypot(*v)
        if norm>1e-15:
            angle_errors.append(math.degrees(math.acos(max(-1,min(1,(u[0]*v[0]+u[1]*v[1])/norm)))))
    # A-E use measured samples only. F evaluates geometric chord deviation
    # from the known reference; it does not fill in missing observations.
    if case=="F_simplification":
        errors=[segment_distance(ref[i],obs[a],obs[b])
                for a,b in zip(indices,indices[1:]) for i in range(a,b)]
        errors.append(0.)
        obs_length=sum(distance(obs[a],obs[b]) for a,b in zip(indices,indices[1:]))
        directions=[]
        for a,b in zip(indices,indices[1:]):
            v=(obs[b][0]-obs[a][0],obs[b][1]-obs[a][1])
            for i in range(a,b):
                u=(ref[i+1][0]-ref[i][0],ref[i+1][1]-ref[i][1])
                norm=math.hypot(*u)*math.hypot(*v)
                if norm>1e-15:
                    directions.append(math.degrees(math.acos(max(-1,min(1,(u[0]*v[0]+u[1]*v[1])/norm)))))
        angle_errors=directions
    else:
        errors=paired_errors
    return {
        "total_samples":len(ref), "observed_samples":len(valid),
        "missing_samples":len(ref)-len(valid), "retained_points":len(indices),
        "coverage_pct":100*len(valid)/len(ref),
        "mean_reference_deviation":mean(errors) if errors else None,
        "p95_reference_deviation":pctile(errors,.95),
        "max_reference_deviation":max(errors,default=None),
        "mean_direction_error_deg":mean(angle_errors) if angle_errors else None,
        "comparable_reference_length":ref_length,
        "comparable_observed_length":obs_length,
        "length_ratio":obs_length/ref_length if ref_length else None,
        "distance_definition":"reference_to_chord" if case=="F_simplification" else "paired_sample",
    }

def plot(rows, curves, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    names=list(fixtures())
    fig,axes=plt.subplots(len(CASES),len(names),figsize=(11.5,15))
    for ri,case in enumerate(CASES):
        for ci,name in enumerate(names):
            ax=axes[ri,ci]
            ref,obs,ix=curves[(case,name)]
            ax.plot(*zip(*ref),color="#9ca3af",lw=3,alpha=.65,label="Reference")
            if case=="F_simplification":
                ax.plot(*zip(*(obs[i] for i in ix)),color="#2563eb",lw=1.7,marker=".",ms=3,label="Simplified")
            else:
                xx=[p[0] if p is not None else math.nan for p in obs]
                yy=[p[1] if p is not None else math.nan for p in obs]
                ax.plot(xx,yy,color="#2563eb",lw=1.5,label="Observation")
            ax.set(xlim=(0,1),ylim=(0,1),aspect="equal")
            row=next(r for r in rows if r["case"]==case and r["shape"]==name)
            ax.set_title(f"{name} | P95={row['p95_reference_deviation']:.4f}",fontsize=8)
            if ci==0:
                ax.set_ylabel(case,fontsize=9)
            ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].legend(loc="lower right",fontsize=7)
    fig.suptitle("Synthetic trajectory geometry benchmark",fontsize=16)
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(out,dpi=150,bbox_inches="tight")
    plt.close(fig)
    return True

def self_test():
    ref=fixtures()["sine_wave"]
    for case in CASES:
        obs,ix=scenario(ref,case,random.Random(42))
        m=evaluate(ref,obs,ix,case)
        if case=="A_clean":
            assert m["max_reference_deviation"]==0 and m["length_ratio"]==1
        if case=="B_translation":
            assert abs(m["mean_reference_deviation"]-.1)<1e-10 and abs(m["length_ratio"]-1)<1e-10
            assert m["mean_direction_error_deg"]<1e-4
        if case=="E_missing":
            assert m["missing_samples"]==20 and m["length_ratio"]==1
        if case=="F_simplification":
            assert m["retained_points"]<len(ref) and m["max_reference_deviation"]<=.01200001
    print("Self-test passed for six synthetic scenarios.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("results/step5_geometry_benchmark"))
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.out.exists():
        p.error(f"Output exists: {args.out}. Choose another --out.")
    args.out.mkdir(parents=True)
    rows=[]; curves={}
    rng=random.Random(42)
    for case,description in CASES.items():
        for name,ref in fixtures().items():
            obs,ix=scenario(ref,case,rng)
            row={"case":case,"shape":name,"description":description,**evaluate(ref,obs,ix,case)}
            rows.append(row)
            curves[(case,name)]=(ref,obs,ix)
    with (args.out/"benchmark.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k:round(v,8) if isinstance(v,float) else v for k,v in r.items()} for r in rows)
    with (args.out/"summary.json").open("x",encoding="utf-8") as f:
        json.dump({"synthetic_only":True,"seed":42,"runs":len(rows),
                   "cases":CASES,"results":rows,
                   "note":"Geometric diagnostics only; no authentication pattern inference."},f,indent=2)
    drawn=plot(rows,curves,args.out/"overview.png")
    for case in CASES:
        r=[x for x in rows if x["case"]==case]
        print(f"{case:20s} coverage={mean(x['coverage_pct'] for x in r):6.2f}%  "
              f"P95(avg)={mean(x['p95_reference_deviation'] for x in r):.5f}  "
              f"length ratio(avg)={mean(x['length_ratio'] for x in r):.3f}")
    print(f"Done: {len(rows)} runs saved to {args.out}")
    if not drawn:
        print("CSV/JSON saved. PNG skipped: matplotlib unavailable.")

if __name__=="__main__":
    main()
