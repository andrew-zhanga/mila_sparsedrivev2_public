"""Compare V2 kernel modes against recorded futures on paired trusted replays.

The recorded target may leak future route information. These imitation metrics
do not measure safety, and a single atomic run is not itself reproducible.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def load(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('atomic', type=Path)
    p.add_argument('fixed', type=Path)
    p.add_argument('drives', nargs='+')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    rows, skipped = [], 0
    for drive in args.drives:
        runs = []
        for folder in (args.atomic, args.fixed):
            info = load(folder / (drive + '_infos.pkl'))['infos']
            results = load(folder / (drive + '_results.pkl'))
            if len(info) != len(results): raise ValueError('Replay count mismatch')
            tokens = [x['token'] for x in info]
            if len(tokens) != len(set(tokens)): raise ValueError('Duplicate frame token')
            runs.append(dict(zip(tokens, zip(info, results))))
        if runs[0].keys() != runs[1].keys(): raise ValueError('Replay tokens differ')
        for token, (info, first) in runs[0].items():
            second_info, second = runs[1][token]
            target = np.asarray(info['gt_ego_fut_trajs'][:6], dtype=float)
            if not np.array_equal(target, np.asarray(second_info['gt_ego_fut_trajs'][:6])):
                raise ValueError('Ground truths differ')
            if not np.array_equal(info['gt_ego_fut_masks'][:6], second_info['gt_ego_fut_masks'][:6]):
                raise ValueError('Ground truth masks differ')
            if len(info['gt_ego_fut_masks']) < 6 or not np.all(info['gt_ego_fut_masks'][:6]) or not np.isfinite(target).all():
                skipped += 1
                continue
            target = np.cumsum(target, axis=0)
            plans = [np.asarray(r['img_bbox']['final_planning'], dtype=float) for r in (first, second)]
            if any(v.shape != (6, 2) or not np.isfinite(v).all() for v in plans):
                raise ValueError('Nonfinite or malformed plan')
            side = 'left' if target[-1, 0] < -2 else ('right' if target[-1, 0] > 2 else 'other')
            rows.append({'drive': drive, 'group': side,
                         'atomic': np.linalg.norm(plans[0][-1] - target[-1]),
                         'fixed': np.linalg.norm(plans[1][-1] - target[-1]),
                         'different': not np.array_equal(*plans)})
    if not rows: raise ValueError('No frames with complete futures')

    def summarize(items):
        return {'frames': len(items), 'atomic_l2_3s_m': float(np.mean([r['atomic'] for r in items])),
                'fixed_l2_3s_m': float(np.mean([r['fixed'] for r in items])),
                'plans_differ': sum(r['different'] for r in items)}

    report = {'overall': summarize(rows), 'skipped_incomplete_future': skipped,
              'by_drive': {x: summarize([r for r in rows if r['drive'] == x]) for x in sorted({r['drive'] for r in rows})},
              'by_group': {x: summarize([r for r in rows if r['group'] == x]) for x in sorted({r['group'] for r in rows})},
              'limitations': ['V2 route targets use the recorded future; metrics are oracle-conditioned imitation errors, not safety or independent navigation.', 'One atomic run varies across runs.', 'Frames are correlated and turn-rich sections were selected using future displacement.']}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
