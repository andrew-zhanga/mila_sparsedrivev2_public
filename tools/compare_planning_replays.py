"""Compare paired slim replays; both inputs may use retrospective navigation.

This measures imitation error, not driving safety. Inputs are pickles produced
locally by infer_custom_slim.py and must not come from untrusted sources.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def load(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def summarize(rows):
    result = {'frames': len(rows)}
    for model in ('v1', 'v2'):
        errors = np.asarray([row[model] for row in rows])
        result[model] = {f'l2_{seconds}s_m': float(errors[:, idx].mean())
                         for seconds, idx in ((1, 1), (2, 3), (3, 5))}
        result[model]['mean_displacement_m'] = float(errors.mean())
        result[model]['all_zero_plan_frames'] = sum(row[model + '_zero'] for row in rows)
        for threshold in (1, 3):
            result[model][f'all_zero_with_recorded_3s_displacement_gt_{threshold}m'] = sum(
                row[model + '_zero'] and row['recorded_displacement_3s_m'] > threshold for row in rows)
        known = [row[model + '_fallback'] for row in rows if row[model + '_fallback'] is not None]
        result[model]['fallback_status_known_frames'] = len(known)
        result[model]['fallback_frames'] = sum(known) if known else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('drives', nargs='+')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    rows, skipped = [], {'incomplete_future': 0, 'nonfinite_prediction': 0}
    for drive in args.drives:
        versions = {}
        for model in ('v1', 'v2'):
            root = args.directory / model
            infos = load(root / (drive + '_infos.pkl'))['infos']
            results = load(root / (drive + '_results.pkl'))
            if len(infos) != len(results):
                raise ValueError(f'{model} {drive}: result count mismatch')
            tokens = [info['token'] for info in infos]
            if len(tokens) != len(set(tokens)):
                raise ValueError(f'{model} {drive}: duplicate frame tokens')
            versions[model] = dict(zip(tokens, zip(infos, results)))
        if versions['v1'].keys() != versions['v2'].keys():
            raise ValueError(f'{drive}: V1 and V2 tokens differ')
        for token, (info, result1) in versions['v1'].items():
            info2, result2 = versions['v2'][token]
            gt = np.asarray(info['gt_ego_fut_trajs'], dtype=float)
            mask = np.asarray(info['gt_ego_fut_masks'])
            if not np.array_equal(gt, np.asarray(info2['gt_ego_fut_trajs'])):
                raise ValueError(f'{token}: ground truths differ')
            if len(mask) < 6 or not np.all(mask[:6]) or not np.isfinite(gt[:6]).all():
                skipped['incomplete_future'] += 1
                continue
            target = np.cumsum(gt[:6], axis=0)
            preds = {name: np.asarray(result['img_bbox']['final_planning'], dtype=float)
                     for name, result in (('v1', result1), ('v2', result2))}
            if any(p.shape != (6, 2) for p in preds.values()):
                raise ValueError(f'{token}: unexpected plan shape')
            if not all(np.isfinite(p).all() for p in preds.values()):
                skipped['nonfinite_prediction'] += 1
                continue
            # Positive x is right in the local planning coordinate system.
            turn = 'left' if target[-1, 0] < -2 else ('right' if target[-1, 0] > 2 else 'straight_or_small_lateral')
            row = {'drive': drive, 'turn': turn,
                   'recorded_displacement_3s_m': float(np.linalg.norm(target[-1]))}
            for name, pred in preds.items():
                row[name] = np.linalg.norm(pred - target, axis=-1)
                row[name + '_zero'] = bool(np.all(pred == 0))
            for name, result in (('v1', result1), ('v2', result2)):
                value = result['img_bbox'].get('planning_fallback')
                row[name + '_fallback'] = None if value is None else bool(value)
            rows.append(row)
    if not rows:
        raise ValueError('No valid paired frames')
    output = {'limitations': ['V1 maneuver command and V2 navigation target are derived from recorded future; this is oracle-conditioned, not live navigation evaluation.', 'L2 measures agreement with recorded motion, not collision risk or driving safety.', f'Frames are correlated within {len(args.drives)} held-out drives.', 'Turn groups use recorded lateral displacement at 3 seconds, with a 2 metre threshold.'],
              'skipped': skipped, 'overall': summarize(rows), 'by_drive': {}, 'by_turn': {}}
    for key, field in (('by_drive', 'drive'), ('by_turn', 'turn')):
        for value in sorted({row[field] for row in rows}):
            output[key][value] = summarize([row for row in rows if row[field] == value])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
