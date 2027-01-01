"""Build factorized vocabularies from prepared TRAIN infos only."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mila_v2.geometry import masked_kmeans, compose
from mila_v2.spec import load_spec


def build_vocabulary(payload, spec, seed=0):
    metadata = payload.get('metadata', {}).get('mila_v2', {})
    if metadata.get('split') != 'train':
        raise ValueError(
            'Vocabularies must be built from prepared training data only')
    if metadata.get('spec') != spec:
        raise ValueError(
            'Prepared data spec differs; regenerate labels or use matching spec'
        )
    infos = payload['infos']
    paths = [i['gt_lat'] for i in infos if np.asarray(i['gt_lat_mask']).all()]
    speeds = [i['gt_lon'] for i in infos if np.asarray(i['gt_lon_mask']).all()]
    path = masked_kmeans(np.asarray(paths), spec['num_paths'], seed)
    velocity = masked_kmeans(np.asarray(speeds), spec['num_velocities'] - 1,
                             seed)
    # Reserve an explicit stop profile so path-length validity always permits a stop candidate.
    velocity = np.concatenate(
        [np.zeros((1, spec['plan_points']), dtype=np.float32), velocity], 0)
    trajectory, mask = compose(path, velocity, spec['plan_dt_s'])
    return path, velocity, trajectory, mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-infos', type=Path, required=True)
    p.add_argument('--validation-infos', type=Path)
    p.add_argument('--spec', type=Path)
    p.add_argument('--out-dir', type=Path, default=Path('data/kmeans_mila_v2'))
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    spec = load_spec(args.spec)
    with args.train_infos.open('rb') as f:
        payload = pickle.load(f)
    if args.validation_infos:
        with args.validation_infos.open('rb') as f:
            validation = pickle.load(f)
        training_tokens = {i['token'] for i in payload['infos']}
        if training_tokens & {i['token'] for i in validation['infos']}:
            p.error('Training and validation frame tokens overlap')
        if {i['scene_token']
                for i in payload['infos']
            } & {i['scene_token']
                 for i in validation['infos']}:
            p.error('Training and validation scenes overlap')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        p.error('Vocabulary directory is not empty; choose a new path')
    path, velocity, trajectory, mask = build_vocabulary(
        payload, spec, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / 'path.npy', path)
    np.save(args.out_dir / 'velocity.npy', velocity)
    np.savez_compressed(args.out_dir / 'trajectory.npz',
                        trajectory=trajectory,
                        trajectory_mask=mask)
    digest = hashlib.sha256('\n'.join(
        sorted(i['token'] for i in payload['infos'])).encode()).hexdigest()
    manifest = dict(
        spec=spec,
        training_frames=len(payload['infos']),
        training_tokens_sha256=digest,
        camera_order=payload['metadata']['mila_v2']['camera_order'],
        training_scenes=sorted({i['scene_token']
                                for i in payload['infos']}),
        seed=args.seed,
        composed_candidate_count=int(len(path) * len(velocity)),
        fully_covered_fraction=float(mask.all(-1).mean()),
        files={
            n: hashlib.sha256((args.out_dir / n).read_bytes()).hexdigest()
            for n in ['path.npy', 'velocity.npy', 'trajectory.npz']
        })
    (args.out_dir /
     'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__': main()
