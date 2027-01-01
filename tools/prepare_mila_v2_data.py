"""Augment trusted MiLa pickle infos with V2 labels and route targets."""
import argparse
import json
import pickle
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mila_v2.data import prepare_infos


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--infos', type=Path, required=True)
    p.add_argument(
        '--navigation',
        type=Path,
        required=True,
        help='JSON token -> {target_point:[x_right,y_forward],source:route}')
    p.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    p.add_argument('--spec',
                   type=Path,
                   default=Path(__file__).resolve().parents[1] /
                   'configs/mila_v2_spec.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--path-lookahead-s', type=float, default=20.)
    p.add_argument('--allow-retrospective-navigation', action='store_true',
                   help='Explicitly allow experimental navigation derived from future recorded poses')
    p.add_argument('--drop-missing-navigation', action='store_true',
                   help='Omit frames without navigation targets; record the count in metadata')
    args = p.parse_args()
    if args.out.exists(): p.error('Output exists; choose a new path')
    with args.infos.open('rb') as f:
        payload = pickle.load(f)
    result = prepare_infos(payload, json.loads(args.navigation.read_text()),
                           json.loads(args.spec.read_text()), args.split,
                           args.path_lookahead_s,
                           allow_retrospective=args.allow_retrospective_navigation,
                           drop_missing_navigation=args.drop_missing_navigation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('wb') as f:
        pickle.dump(result, f)
    print(
        json.dumps(dict(output=str(args.out),
                        frames=len(result['infos']),
                        fully_valid_paths=sum(
                            bool(i['gt_lat_mask'].all())
                            for i in result['infos'])),
                   indent=2))


if __name__ == '__main__': main()
