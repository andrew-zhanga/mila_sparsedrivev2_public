import unittest
import numpy as np
from mila_v2.geometry import factorize, compose, masked_kmeans
from mila_v2.data import prepare_infos, navigation_target
from mila_v2.spec import load_spec
from tests.fixtures import fake_infos

class GeometryTests(unittest.TestCase):

    def test_straight_units_and_roundtrip(self):
        gt = factorize(np.tile([0., 1.], (6, 1)), np.ones(6), path_points=6)
        np.testing.assert_allclose(gt['gt_lon'], 2.)
        np.testing.assert_allclose(gt['gt_lat'][:, 1], np.arange(1, 7))
        traj, mask = compose(gt['gt_lat'][None], gt['gt_lon'][None])
        np.testing.assert_allclose(traj[0, 0], gt['gt_traj'])
        self.assertTrue(mask.all())

    def test_stop_and_duplicate_positions(self):
        gt = factorize(np.zeros((6, 2)), np.ones(6))
        self.assertFalse(gt['gt_lat_mask'].any())
        traj, mask = compose(np.zeros((1, 5, 2)), np.zeros((1, 6)))
        self.assertTrue(mask.all())
        self.assertEqual(float(traj.sum()), 0.)

    def test_gap_never_interpolated(self):
        gt = factorize(np.tile([0., 1.], (6, 1)), [1, 1, 0, 1, 1, 1],
                       path_points=6)
        np.testing.assert_array_equal(gt['gt_traj_mask'], [1, 1, 0, 0, 0, 0])
        self.assertEqual(int(gt['gt_lat_mask'].sum()), 2)

    def test_invalid_tail_nan_is_ignored(self):
        future = np.tile([0., 1.], (6, 1))
        future[2:] = np.nan
        gt = factorize(future, [1, 1, 0, 0, 0, 0])
        self.assertTrue(np.isfinite(gt['gt_traj']).all())

    def test_short_path_does_not_extrapolate(self):
        _, mask = compose(np.array([[[0., 1.], [0., 2.]]]),
                          np.array([[2., 2., 2., 2., 2., 2.]]))
        np.testing.assert_array_equal(mask[0, 0], [1, 1, 0, 0, 0, 0])

    def test_composition_uses_geometry_not_point_index(self):
        paths = np.array([[[0., 2.], [0., 5.]]])
        traj, mask = compose(paths, np.array([[2., 4., 4.]]), dt=.5)
        np.testing.assert_allclose(traj[0, 0, :, 1], [1., 3., 5.])
        self.assertTrue(mask.all())

    def test_kmeans_reproducible_and_insufficient_data_rejected(self):
        x = np.arange(40, dtype=float).reshape(10, 2, 2)
        np.testing.assert_allclose(masked_kmeans(x, 3, 8),
                                   masked_kmeans(x, 3, 8))
        with self.assertRaises(ValueError):
            masked_kmeans(x, 11)
        with self.assertRaises(ValueError):
            masked_kmeans(np.zeros((5, 2)), 2)

class DataTests(unittest.TestCase):

    def test_navigation_cannot_default_to_future(self):
        for record in [{}, {
                'target_point': [0, 3],
                'source': 'ego_future'
        }, {
                'target_point': [0, float('nan')],
                'source': 'route'
        }]:
            with self.assertRaises(ValueError):
                navigation_target(record)

    def test_prepared_data_has_long_path_and_split_provenance(self):
        payload = fake_infos()
        spec = load_spec()
        spec['path_points'] = 7
        nav = {
            i['token']: dict(target_point=[0, 20], source='route')
            for i in payload['infos']
        }
        result = prepare_infos(payload, nav, spec, 'train')
        self.assertEqual(result['metadata']['mila_v2']['split'], 'train')
        self.assertTrue(result['infos'][0]['gt_lat_mask'].all())
        np.testing.assert_allclose(result['infos'][0]['gt_lat'][:, 1],
                                   np.arange(1, 8),
                                   atol=1e-5)
        self.assertNotIn('gt_lat', payload['infos'][0])

    def test_missing_route_and_cross_scene_future_rejected(self):
        p = fake_infos()
        spec = load_spec()
        with self.assertRaises(ValueError):
            prepare_infos(p, {}, spec, 'train')
        for i in p['infos'][1:]:
            i['scene_token'] = 'other'
        nav = {
            i['token']: dict(target_point=[0, 20], source='route')
            for i in p['infos']
        }
        result = prepare_infos(p, nav, spec, 'train')
        # First scene has no later poses: only its provided 3 s target may be used.
        self.assertEqual(int(result['infos'][0]['gt_lat_mask'].sum()), 6)

    def test_pose_gap_limits_path(self):
        p = fake_infos()
        for i in p['infos'][10:]:
            i['timestamp'] += 1000000
        nav = {
            i['token']: dict(target_point=[0, 20], source='route')
            for i in p['infos']
        }
        result = prepare_infos(p, nav, load_spec(), 'train')
        self.assertLessEqual(int(result['infos'][0]['gt_lat_mask'].sum()), 1)
