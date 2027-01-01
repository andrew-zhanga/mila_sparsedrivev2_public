"""Exercise path/speed factorization and composition using synthetic geometry only."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mila_v2.geometry import factorize, compose
from mila_v2.route import RouteTarget


def main():
    observed = np.tile([0.0, 1.0], (6, 1))
    labels = factorize(observed, np.ones(6), path_points=6)
    distance = np.arange(1, 61, dtype=float)
    paths = np.stack([
        np.column_stack([np.zeros_like(distance), distance]),
        np.column_stack([-0.01 * distance ** 2, distance]),
        np.column_stack([0.01 * distance ** 2, distance]),
    ])
    speeds = np.array([[speed] * 6 for speed in (0.0, 2.0, 5.0, 10.0)])
    trajectories, valid = compose(paths, speeds, dt=0.5)
    target, metadata = RouteTarget([[0, 0, 0], [0, 100, 0]]).target(np.eye(4))
    print(json.dumps({
        "source": "synthetic example; no trained model or recorded drive",
        "candidate_shape": list(trajectories.shape),
        "fully_covered_candidates": int(valid.all(-1).sum()),
        "recovered_speed_mps": labels["gt_lon"].tolist(),
        "example_six_point_plan": trajectories[0, 2].tolist(),
        "synthetic_route_target": target.tolist(),
        "coordinate_system": "x right, y forward, metres",
    }, indent=2))


if __name__ == "__main__":
    main()
