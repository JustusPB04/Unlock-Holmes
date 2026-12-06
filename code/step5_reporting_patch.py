#!/usr/bin/env python3
"""Create a reporting-only copy of the existing Step 5 v6 source.

No changes to inference, node selection, scoring, grid parameters or trajectory
processing. Adds an unmodified-observation plot and provenance notes.
"""
import argparse
import ast
from pathlib import Path

HELPER = '''
def write_observation_report(out, rows, calibration_path, prior, gaps, candidate_count):
    """Report observed data without aligning, interpolating or interpreting it."""
    import hashlib
    calibration = None
    if calibration_path is not None:
        data = calibration_path.read_bytes()
        parsed = json.loads(data.decode('utf-8-sig'))
        calibration = {
            'provided': True,
            'filename': calibration_path.name,
            'sha256': hashlib.sha256(data).hexdigest(),
            'declared_source': parsed.get('source', 'unspecified'),
            'independently_verified': False,
        }
    else:
        calibration = {'provided': False, 'independently_verified': False}
    valid_rows = [r for r in rows if r['u'] is not None and r['v'] is not None]
    total = len(rows)
    report = {
        'report_version': 'v6_reporting_1',
        'inference_changed': False,
        'observed_frames': len(valid_rows),
        'input_rows': total,
        'observed_ratio': len(valid_rows) / total if total else None,
        'interpolated_frames': len(gaps.get('interpolated_frames', [])),
        'disconnected_run_count': len(gaps.get('run_frame_ranges', [])),
        'saved_grid_hypotheses': candidate_count,
        'score_is_probability': False,
        'calibration': calibration,
        'note': 'Observed trajectory is drawn unmodified. No gap filling or grid snapping is applied to this plot. Calibration provenance is not proof of accuracy.',
    }
    (out/'observation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(7, 7))
    if calibration_path is not None:
        cx, cy, sx, sy = prior
        xx = [cx + (j-1)*sx for j in range(3)]
        yy = [cy + (j-1)*sy for j in range(3)]
        ax.scatter([x for y in yy for x in xx],
                   [y for y in yy for x in xx], s=35, facecolors='none',
                   edgecolors='#9ca3af', label='Provided reference grid')
    chunks = []
    chunk = []
    previous = None
    for r in rows:
        f = r['frame']
        if r['u'] is None or r['v'] is None:
            if chunk:
                chunks.append(chunk)
                chunk = []
            previous = None
            continue
        if chunk and f != previous + 1:
            chunks.append(chunk)
            chunk = []
        chunk.append((r['u'], r['v']))
        previous = f
    if chunk:
        chunks.append(chunk)
    for i, segment in enumerate(chunks):
        ax.plot([p[0] for p in segment], [p[1] for p in segment],
                color='#d97706', lw=1.6, marker='.' if len(segment) == 1 else None,
                label='Observed trajectory (no reconstruction)' if i == 0 else None)
    ax.set(xlim=(0,1), ylim=(1,0), xlabel='u', ylabel='v',
           title='Observed trajectory | reference grid (if provided)')
    ax.set_aspect('equal')
    if chunks or calibration_path is not None:
        ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'observed_trajectory.png', dpi=150)
    plt.close(fig)
'''

OLD = "    (a.out/'pattern_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')"
NEW = """    result['calibration_file_supplied'] = bool(calibrated)
    result['calibration_independently_verified'] = False
    result['score_is_probability'] = False
    result['candidate_correctness_verified'] = False
    if calibrated:
        warnings.append('Calibration file supplied; independent measurement has not been verified.')
    if len(distinct) == 1:
        warnings.append('Only one distinct result is recorded; alternative-result uncertainty cannot be estimated from this output.')
    write_observation_report(a.out, rows, a.calibration, prior, gaps, len(hs))
""" + OLD

def patch(source):
    if source.count(OLD) != 1 or source.count('def main():') != 1:
        raise ValueError('Source does not match the supported v6 reporting layout; original left untouched.')
    updated = source.replace('def main():', HELPER + '\n\ndef main():', 1).replace(OLD, NEW, 1)
    ast.parse(updated)
    # Ensure inference functions have exactly the same AST as the source.
    before = {n.name: ast.dump(n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    after = {n.name: ast.dump(n) for n in ast.parse(updated).body if isinstance(n, ast.FunctionDef)}
    for name, tree in before.items():
        if name != 'main' and after.get(name) != tree:
            raise AssertionError(f'Unexpected modification of {name}')
    return updated

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('code/step5_pattern_infer_v6.py'))
    p.add_argument('--out',type=Path,default=Path('code/step5_pattern_infer_v6_report.py'))
    a=p.parse_args()
    if a.out.exists():
        p.error(f'Output already exists: {a.out}')
    try:
        updated=patch(a.source.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError) as e:
        p.error(str(e))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8',newline='\n') as f:
        f.write(updated)
    print('Created:',a.out)
    print('Reporting only; prediction logic and original source unchanged.')

if __name__=='__main__':
    main()
