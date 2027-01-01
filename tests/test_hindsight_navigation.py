import unittest
import numpy as np
from tools.build_hindsight_navigation import generate
from mila_v2.data import prepare_infos
from mila_v2.spec import load_spec
from tests.fixtures import fake_infos


def frame(i, x=0., y=0., timestamp=None, recording='drive', rotation=None):
    return dict(token=str(i), map_location=recording, timestamp=int((i * .1 if timestamp is None else timestamp)*1e6),
                ego2global_translation=[x,y,0], ego2global_rotation=rotation or [1,0,0,0],
                lidar2ego_translation=[0,0,0], lidar2ego_rotation=[1,0,0,0])


class HindsightTests(unittest.TestCase):
    def test_straight_and_insufficient_tail(self):
        infos = [frame(i, y=i) for i in range(51)]
        nav, report = generate(infos, lookahead=30, spacing=5)
        np.testing.assert_allclose(nav['0']['target_point'], [0,30])
        self.assertEqual(nav['0']['source'], 'retrospective_recorded_route')
        self.assertEqual(report['generated'],21)
        self.assertEqual(report['omitted'],30)

    def test_gap_and_recording_boundary_not_bridged(self):
        infos = [frame(i, y=i) for i in range(4)] + [frame(4+i, y=4+i, timestamp=2+i*.1) for i in range(4)]
        nav, report = generate(infos, lookahead=5, spacing=1)
        self.assertFalse(nav)
        self.assertEqual(report['segments'],2)
        infos = [frame(i, y=i, recording='a' if i < 4 else 'b') for i in range(8)]
        self.assertFalse(generate(infos,lookahead=5,spacing=1)[0])

    def test_rotation(self):
        q=[2**-.5, 0, 0, 2**-.5]
        infos=[frame(i,x=-i,rotation=q) for i in range(20)]
        nav,_=generate(infos,lookahead=10,spacing=2)
        np.testing.assert_allclose(nav['0']['target_point'],[0,10],atol=1e-4)

    def test_reject_duplicate_and_bad_configuration(self):
        with self.assertRaises(ValueError): generate([frame(0),frame(0)])
        with self.assertRaises(ValueError): generate([frame(0)],lookahead=0)

    def test_retrospective_requires_opt_in_and_missing_frames_reset_sequence(self):
        payload = fake_infos()
        for item in payload['infos']:
            item['sweeps'] = [{'previous': True}]
        nav = {item['token']: dict(target_point=[0, 20], source='retrospective_recorded_route')
               for item in payload['infos'] if item['token'] != 'drive_1'}
        with self.assertRaises(ValueError):
            prepare_infos(payload, nav, load_spec(), 'train', drop_missing_navigation=True)
        result = prepare_infos(payload, nav, load_spec(), 'train',
                               allow_retrospective=True, drop_missing_navigation=True)
        self.assertEqual(len(result['infos']), 39)
        self.assertEqual(result['infos'][1]['sweeps'], [])
        self.assertEqual(result['metadata']['mila_v2']['dropped_missing_navigation'], 1)
        self.assertIn('future poses', result['metadata']['mila_v2']['navigation'])

if __name__ == '__main__': unittest.main()
