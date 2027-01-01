import unittest
import numpy as np
from mila_v2.route import RouteTarget

class RouteTests(unittest.TestCase):
    def test_world_to_lidar_and_progress(self):
        r=RouteTarget([[0,0,0],[0,100,0]],lookahead_m=30)
        pose=np.eye(4); pose[1,3]=10
        target,meta=r.target(pose);np.testing.assert_allclose(target,[0,30]);self.assertAlmostEqual(meta['route_progress_m'],10)
        pose[1,3]=12;self.assertAlmostEqual(r.target(pose)[1]['route_progress_m'],12)
    def test_rotated_pose(self):
        r=RouteTarget([[0,0,0],[0,100,0]],lookahead_m=30)
        pose=np.eye(4); pose[:2,:2]=[[0,-1],[1,0]]
        np.testing.assert_allclose(r.target(pose)[0],[30,0],atol=1e-6)
    def test_rejects_offroute_end_and_bad_pose(self):
        r=RouteTarget([[0,0,0],[0,40,0]],lookahead_m=30)
        p=np.eye(4);p[0,3]=6
        with self.assertRaisesRegex(ValueError,'too far'):r.target(p)
        p=np.eye(4);p[1,3]=11
        with self.assertRaisesRegex(ValueError,'Insufficient'):r.target(p)
        p=np.eye(4);p[0,0]=2
        with self.assertRaisesRegex(ValueError,'rigid'):r.target(p)
    def test_loop_ambiguous_without_initial_progress(self):
        points=[[0,0,0],[0,40,0],[.1,40,0],[.1,0,0]]
        with self.assertRaisesRegex(ValueError,'Ambiguous'):RouteTarget(points,lookahead_m=10).target(np.eye(4))
        route=RouteTarget(points,lookahead_m=10,initial_progress_m=0,max_advance_m=20)
        self.assertAlmostEqual(route.target(np.eye(4))[1]['route_progress_m'],0)
    def test_reject_duplicate_points(self):
        with self.assertRaises(ValueError):RouteTarget([[0,0,0],[0,0,0]])
    def test_wrong_way_is_rejected(self):
        route=RouteTarget([[0,0,0],[0,100,0]])
        pose=np.eye(4);pose[:2,:2]=[[-1,0],[0,-1]]
        with self.assertRaisesRegex(ValueError,'heading'):route.target(pose)

if __name__=='__main__':unittest.main()
