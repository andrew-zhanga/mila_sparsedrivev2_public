import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class ComparisonTests(unittest.TestCase):
    def test_paired_errors_and_incomplete_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            infos = [{'token': 'drive_0', 'gt_ego_fut_trajs': np.tile([0., 1.], (6, 1)),
                      'gt_ego_fut_masks': np.ones(6)},
                     {'token': 'drive_1', 'gt_ego_fut_trajs': np.zeros((6, 2)),
                      'gt_ego_fut_masks': np.zeros(6)}]
            for name, scale in (('v1', 1.), ('v2', 2.)):
                folder = root / name
                folder.mkdir()
                results = [{'img_bbox': {'final_planning': np.tile([0., scale], (6, 1)) * np.arange(1, 7)[:, None]}}
                           for _ in infos]
                if name == 'v2':
                    results[0]['img_bbox']['planning_fallback'] = True
                for suffix, payload in (('infos', {'infos': infos}), ('results', results)):
                    with (folder / f'drive_{suffix}.pkl').open('wb') as handle:
                        pickle.dump(payload, handle)
            script = Path(__file__).resolve().parents[1] / 'tools/compare_planning_replays.py'
            output = root / 'metrics.json'
            subprocess.run([sys.executable, str(script), str(root), 'drive', '--out', str(output)],
                           check=True, stdout=subprocess.DEVNULL)
            metrics = json.loads(output.read_text())
            self.assertEqual(metrics['overall']['frames'], 1)
            self.assertEqual(metrics['skipped']['incomplete_future'], 1)
            self.assertEqual(metrics['overall']['v1']['l2_3s_m'], 0.)
            self.assertEqual(metrics['overall']['v2']['l2_3s_m'], 6.)
            self.assertEqual(metrics['overall']['v1']['fallback_status_known_frames'], 0)
            self.assertIsNone(metrics['overall']['v1']['fallback_frames'])
            self.assertEqual(metrics['overall']['v2']['fallback_frames'], 1)


if __name__ == '__main__':
    unittest.main()
