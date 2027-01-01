import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class RepeatabilityComparisonTests(unittest.TestCase):
    def test_matching_tokens_and_plan_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, offset in (('first', 0.), ('second', 1.)):
                folder = root / name
                folder.mkdir()
                infos = {'infos': [{'token': 'drive_0'}, {'token': 'drive_1'}]}
                plans = [np.zeros((6, 2)), np.full((6, 2), offset)]
                results = [{'img_bbox': {'final_planning': x}} for x in plans]
                for suffix, payload in (('infos', infos), ('results', results)):
                    with (folder / f'drive_{suffix}.pkl').open('wb') as f:
                        pickle.dump(payload, f)
            script = Path(__file__).resolve().parents[1] / 'tools/compare_v2_repeatability.py'
            report = root / 'report.json'
            subprocess.run([sys.executable, str(script), str(root / 'first'), str(root / 'second'),
                            'drive', '--out', str(report)], check=True, stdout=subprocess.DEVNULL)
            result = json.loads(report.read_text())
            self.assertEqual(result['frames'], 2)
            self.assertEqual(result['exact_plan_matches'], 1)
            self.assertAlmostEqual(result['max_3s_endpoint_difference_m'], np.sqrt(2))

    def test_kernel_accuracy_uses_paired_future_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            infos = [{'token': 'drive_0', 'gt_ego_fut_trajs': np.tile([0., 1.], (6, 1)),
                      'gt_ego_fut_masks': np.ones(6)},
                     {'token': 'drive_1', 'gt_ego_fut_trajs': np.zeros((6, 2)),
                      'gt_ego_fut_masks': np.zeros(6)}]
            for name, scale in (('atomic', 1.), ('fixed', 2.)):
                folder = root / name
                folder.mkdir()
                plan = np.tile([0., scale], (6, 1)) * np.arange(1, 7)[:, None]
                results = [{'img_bbox': {'final_planning': plan}} for _ in infos]
                for suffix, payload in (('infos', {'infos': infos}), ('results', results)):
                    with (folder / f'drive_{suffix}.pkl').open('wb') as f: pickle.dump(payload, f)
            script = Path(__file__).resolve().parents[1] / 'tools/compare_v2_kernel_accuracy.py'
            output = root / 'report.json'
            subprocess.run([sys.executable, str(script), str(root / 'atomic'), str(root / 'fixed'),
                            'drive', '--out', str(output)], check=True, stdout=subprocess.DEVNULL)
            data = json.loads(output.read_text())
            self.assertEqual(data['overall']['frames'], 1)
            self.assertEqual(data['skipped_incomplete_future'], 1)
            self.assertEqual(data['overall']['atomic_l2_3s_m'], 0.)
            self.assertEqual(data['overall']['fixed_l2_3s_m'], 6.)


if __name__ == '__main__': unittest.main()
