"""Precompute V2 labels from MiLa's existing info files, without importing the model."""
from collections import defaultdict
import numpy as np
from .geometry import factorize

NAVIGATION_SOURCES = ('route', 'manual_navigation', 'external_navigation')
RETROSPECTIVE_SOURCE = 'retrospective_recorded_route'
TARGET_KEYS = ('gt_lat', 'gt_lat_mask', 'gt_lon', 'gt_lon_mask', 'gt_traj',
               'gt_traj_mask')


def quaternion_matrix(wxyz):
    q = np.asarray(wxyz, dtype=float)
    if q.shape != (
            4, ) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-10:
        raise ValueError('Invalid wxyz pose quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def global_pose(info):

    def transform(prefix):
        t = np.eye(4)
        t[:3, :3] = quaternion_matrix(info[prefix + '_rotation'])
        t[:3, 3] = info[prefix + '_translation']
        return t

    return transform('ego2global') @ transform('lidar2ego')


def navigation_target(record, allow_retrospective=False):
    if not isinstance(record,
                      dict) or (record.get('source') not in NAVIGATION_SOURCES and not
                                (allow_retrospective and record.get('source') == RETROSPECTIVE_SOURCE)):
        raise ValueError(
            'Navigation records need a genuine route/manual_navigation/external_navigation source'
        )
    target = np.asarray(record.get('target_point'), dtype=np.float32)
    if target.shape != (2, ) or not np.isfinite(target).all():
        raise ValueError(
            'target_point must be finite [x_right,y_forward] in the current model frame'
        )
    return target


def prepare_infos(payload,
                  navigation,
                  spec,
                  split,
                  path_lookahead_s=20.,
                  max_gap_s=.25,
                  allow_retrospective=False,
                  drop_missing_navigation=False):
    if split not in ('train', 'val', 'test'):
        raise ValueError('Explicit train/val/test split required')
    infos = payload['infos']
    if not infos:
        raise ValueError('Info file is empty')
    tokens = [i['token'] for i in infos]
    if len(set(tokens)) != len(tokens):
        raise ValueError('Duplicate frame tokens in input')
    # Validate the sidecar before calculating future poses for every frame.
    # In particular, a missing route should not waste a full preprocessing run.
    targets = {}
    sources = set()
    for token in tokens:
        if token not in navigation:
            if drop_missing_navigation:
                continue
            raise ValueError('Missing navigation target for ' + token)
        targets[token] = navigation_target(navigation[token], allow_retrospective)
        sources.add(navigation[token]['source'])
    if not targets:
        raise ValueError('No frames have navigation targets')
    groups = defaultdict(list)
    poses = {}
    for i, info in enumerate(infos):
        if len(info.get('cams', {})) != spec['num_cameras']:
            raise ValueError('Expected seven calibrated cameras for ' +
                             info['token'])
        if len(info['gt_ego_fut_trajs']) != spec['plan_points']:
            raise ValueError('Ego future horizon differs from V2 spec')
        groups[info['scene_token']].append(i)
        poses[i] = global_pose(info)
    labels = {}
    for group in groups.values():
        group.sort(key=lambda i: infos[i]['timestamp'])
        times = np.array([infos[i]['timestamp'] * 1e-6 for i in group])
        if np.any(np.diff(times) <= 0):
            raise ValueError('Non-increasing timestamps within a scene')
        for offset, i in enumerate(group):
            future = []
            origin_inv = np.linalg.inv(poses[i])
            for j in range(offset + 1, len(group)):
                if times[j] - times[j - 1] > max_gap_s or times[j] - times[
                        offset] > path_lookahead_s:
                    break
                future.append((origin_inv @ poses[group[j]])[:2, 3])
            # The short ego labels remain usable at a scene end; no fabricated long path.
            kwargs = {}
            if future:
                kwargs = dict(path_positions=np.asarray(future),
                              path_mask=np.ones(len(future), dtype=bool))
            labels[i] = factorize(infos[i]['gt_ego_fut_trajs'],
                                  infos[i]['gt_ego_fut_masks'],
                                  dt=spec['plan_dt_s'],
                                  path_points=spec['path_points'],
                                  path_interval=spec['path_interval_m'],
                                  **kwargs)
    result = []
    camera_order = None
    previous_index = None
    for i, info in enumerate(infos):
        if info['token'] not in targets:
            continue
        order = list(info['cams'])
        if camera_order is None:
            camera_order = order
        elif order != camera_order:
            raise ValueError(
                'Camera order changes between samples; normalize it before preparation'
            )
        record = navigation[info['token']]
        item = dict(info,
                    **labels[i],
                    tp_near=targets[info['token']],
                    navigation_source=record['source'])
        if previous_index is not None and (i != previous_index + 1 or
            info['scene_token'] != infos[previous_index]['scene_token'] or
            not 0 < (info['timestamp'] - infos[previous_index]['timestamp']) * 1e-6 <= max_gap_s):
            # The sequential sampler treats an empty sweeps list as a reset.
            item['sweeps'] = []
        result.append(item)
        previous_index = i
    metadata = dict(payload.get('metadata', {}))
    metadata['mila_v2'] = dict(
        schema_version=1,
        split=split,
        spec=spec,
        camera_order=camera_order,
        navigation_sources=sorted(sources),
        navigation=('retrospective recorded route: uses future poses; not independent evaluation or online navigation'
                    if RETROSPECTIVE_SOURCE in sources else 'explicit per-frame navigation sidecar'),
        dropped_missing_navigation=len(infos) - len(result),
        path_lookahead_s=path_lookahead_s,
        max_gap_s=max_gap_s)
    return dict(infos=result, metadata=metadata)
