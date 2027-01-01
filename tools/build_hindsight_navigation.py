"""Generate experimental retrospective route-target candidates from recorded poses.

These targets use future recorded positions. They are not logged navigation commands,
independent evaluation inputs, or a live route provider. Never use untrusted pickle.
"""
import argparse
from collections import defaultdict, Counter
import json
import pickle
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mila_v2.data import global_pose


def generate(infos, lookahead=30.0, spacing=5.0, max_gap=0.25, max_speed=35.0):
    if not all(np.isfinite([lookahead, spacing, max_gap, max_speed])) or min(lookahead, spacing, max_gap, max_speed) <= 0:
        raise ValueError('Distances, max gap and max speed must be positive and finite')
    groups = defaultdict(list)
    tokens = set()
    for info in infos:
        token = info['token']
        if token in tokens:
            raise ValueError('Duplicate token: ' + token)
        tokens.add(token)
        # map_location identifies the source recording; scene_token may be an
        # artificial 200-frame training boundary. Missing split frames create gaps.
        groups[info['map_location']].append(info)
    records, reasons = {}, Counter()
    segments = []
    for drive, group in groups.items():
        group.sort(key=lambda i: i['timestamp'])
        current = []
        for info in group:
            pose = global_pose(info)
            if not np.isfinite(pose).all():
                raise ValueError('Non-finite pose: ' + info['token'])
            timestamp = info['timestamp'] * 1e-6
            if current:
                dt = timestamp - current[-1][1]
                if dt <= 0:
                    raise ValueError('Non-increasing drive timestamps: ' + drive)
                distance = np.linalg.norm(pose[:2, 3] - current[-1][2][:2, 3])
                if dt > max_gap or distance / dt > max_speed:
                    segments.append(current)
                    current = []
            current.append((info, timestamp, pose))
        if current:
            segments.append(current)
    for segment in segments:
        positions = np.array([item[2][:3, 3] for item in segment])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1))]
        unique_arc, indices = np.unique(arc, return_index=True)
        if len(unique_arc) < 2:
            reasons['insufficient_future_distance'] += len(segment)
            continue
        # Sparse geometry prevents simply passing the dense 10 Hz trajectory.
        # It is still derived from that trajectory and can leak future choices.
        route_s = np.r_[np.arange(0., unique_arc[-1], spacing), unique_arc[-1]]
        route = np.column_stack([np.interp(route_s, unique_arc, positions[indices, k]) for k in range(3)])
        for idx, (info, timestamp, pose) in enumerate(segment):
            target_s = arc[idx] + lookahead
            if target_s > route_s[-1]:
                reasons['insufficient_future_distance'] += 1
                continue
            world = np.array([np.interp(target_s, route_s, route[:, k]) for k in range(3)])
            local = pose[:3, :3].T @ (world - pose[:3, 3])
            if not np.isfinite(local).all():
                raise ValueError('Non-finite target: ' + info['token'])
            records[info['token']] = dict(target_point=local[:2].round(4).tolist(),
                                           source='retrospective_recorded_route',
                                           route_lookahead_m=lookahead,
                                           route_spacing_m=spacing)
    return records, dict(frames=len(infos), generated=len(records), omitted=len(infos)-len(records),
                         omission_reasons=dict(reasons), recordings=len(groups), segments=len(segments),
                         lookahead_m=lookahead, route_spacing_m=spacing, max_gap_s=max_gap,
                         max_speed_mps=max_speed,
                         warning='Uses future recorded poses; experimental offline candidates only, not independent navigation or live inputs.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--infos', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--lookahead-m', type=float, default=30.)
    p.add_argument('--route-spacing-m', type=float, default=5.)
    p.add_argument('--max-gap-s', type=float, default=.25)
    p.add_argument('--max-speed-mps', type=float, default=35.)
    a = p.parse_args()
    if a.out.exists() or a.report.exists():
        p.error('Output or report already exists; choose new paths')
    with a.infos.open('rb') as f:
        payload = pickle.load(f)
    records, report = generate(payload['infos'], a.lookahead_m, a.route_spacing_m, a.max_gap_s, a.max_speed_mps)
    for path in (a.out, a.report): path.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f: json.dump(records, f, separators=(',', ':'))
    with a.report.open('x') as f: json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
