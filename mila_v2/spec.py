"""Single source of truth for preprocessing, vocabularies and model configuration."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_spec(path=None):
    spec = json.loads(
        Path(path or ROOT / 'configs/mila_v2_spec.json').read_text())
    if spec['num_cameras'] != 7 or spec['model_axes'] != 'x_right_y_forward':
        raise ValueError('MiLa camera/coordinate contract changed')
    if spec['plan_points'] != 6 or spec['plan_dt_s'] != .5 or spec[
            'observation_dt_s'] != .1:
        raise ValueError(
            'MiLa planning/control contract is six 0.5 s points at 10 Hz observation rate'
        )
    for key in ['path_points', 'num_paths', 'num_velocities']:
        if not isinstance(spec[key], int) or spec[key] < 1:
            raise ValueError('Invalid ' + key)
    if spec['path_interval_m'] <= 0:
        raise ValueError('Invalid path interval')
    if spec['num_velocities'] < 2:
        raise ValueError(
            'Velocity vocabulary needs a stop profile plus at least one clustered profile'
        )
    previous = (spec['num_paths'], spec['num_velocities'])
    if len(spec['filter_num']) != 2:
        raise ValueError('Ported V13 graph uses two coarse filtering stages')
    for counts in spec['filter_num']:
        if any(not isinstance(k, int) or k < 1 or k > p
               for k, p in zip(counts, previous)) or len(counts) != 2:
            raise ValueError(
                'Filtering counts must be positive and non-increasing')
        previous = counts
    geometry = spec['ego_geometry']
    if geometry['ego_length'] <= 0 or geometry[
            'ego_width'] <= 0 or geometry.get('margin', 0) < 0:
        raise ValueError('Invalid ego collision geometry')
    return spec
