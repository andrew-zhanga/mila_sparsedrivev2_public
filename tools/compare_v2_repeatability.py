"""Compare full plans from two trusted slim replay directories, by frame token."""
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
    p.add_argument('first', type=Path)
    p.add_argument('second', type=Path)
    p.add_argument('drives', nargs='+')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    counts = {'frames': 0, 'exact_plan_matches': 0, 'nonfinite_plans': 0}
    deltas = []
    per_drive = {}
    for drive in args.drives:
        replays = []
        for folder in (args.first, args.second):
            infos = load(folder / (drive + '_infos.pkl'))['infos']
            results = load(folder / (drive + '_results.pkl'))
            if len(infos) != len(results): raise ValueError('Replay result count mismatch')
            tokens = [info['token'] for info in infos]
            if len(tokens) != len(set(tokens)): raise ValueError('Duplicate frame token')
            replays.append(dict(zip(tokens, results)))
        if replays[0].keys() != replays[1].keys(): raise ValueError('Replay tokens differ')
        matched = 0
        for token, result in replays[0].items():
            first = np.asarray(result['img_bbox']['final_planning'])
            second = np.asarray(replays[1][token]['img_bbox']['final_planning'])
            if first.shape != (6, 2) or second.shape != (6, 2): raise ValueError('Unexpected plan shape')
            counts['frames'] += 1
            if not np.isfinite(first).all() or not np.isfinite(second).all():
                counts['nonfinite_plans'] += 1
                continue
            same = bool(np.array_equal(first, second))
            counts['exact_plan_matches'] += same
            matched += same
            deltas.append(float(np.linalg.norm(first[-1] - second[-1])))
        per_drive[drive] = {'frames': len(replays[0]), 'exact_plan_matches': matched}
    if not deltas: raise ValueError('No finite plans')
    report = {**counts, 'mean_3s_endpoint_difference_m': float(np.mean(deltas)),
              'p95_3s_endpoint_difference_m': float(np.percentile(deltas, 95)),
              'max_3s_endpoint_difference_m': float(np.max(deltas)),
              'by_drive': per_drive,
              'scope': 'compares final six-point plans, not all internal tensors or safety'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
