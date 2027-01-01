import importlib.util
import unittest
import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from mila_v2.blocks import LatLonPredModuleV13, TrajPredModule
    from mila_v2.planning import (distance_targets, ClassificationLoss, select_trajectory, rectangle_corners, rectangles_overlap, collision_targets)

@unittest.skipUnless(HAS_TORCH, "optional PyTorch dependency is not installed")
class PlannerTests(unittest.TestCase):

    def test_masked_target_and_all_invalid_sample(self):
        anchors = torch.zeros(2, 3, 6, 2)
        target = torch.zeros(2, 6, 2)
        target[1] = torch.nan
        mask = torch.ones(2, 6)
        mask[1] = 0
        distance, weight = distance_targets(anchors, target, mask)
        self.assertTrue(torch.isfinite(distance).all())
        self.assertEqual(weight[1].item(), 0.)

    def test_focal_loss_backward(self):
        pred = torch.randn(2, 5, requires_grad=True)
        loss = ClassificationLoss()(pred, torch.tensor([1, 3]),
                                    torch.tensor([[1.], [0.]]))
        loss.backward()
        self.assertGreater(pred.grad[0].abs().sum().item(), 0)
        self.assertEqual(pred.grad[1].abs().sum().item(), 0)

    def test_filtering_preserves_path_velocity_pairing(self):
        torch.manual_seed(13)
        block = LatLonPredModuleV13(embed_dims=16, plan_config={})
        paths = torch.randn(2, 5, 4, 2)
        speeds = torch.randn(2, 3, 6)
        path_features = torch.randn(2, 5, 16, requires_grad=True)
        speed_features = torch.randn(2, 3, 16, requires_grad=True)
        traj = torch.zeros(2, 5, 3, 6, 2)
        for p in range(5):
            for v in range(3):
                traj[:, p, v] = 100 * p + v
        result = block(path_features, speed_features, paths, speeds, traj,
                       torch.ones(2, 5, 3, 6), (2, 2))
        pf, vf, pa, va, _, _, tf, ta, tm = result
        self.assertEqual(tf.shape, (2, 4, 16))
        for b in range(2):
            for p in range(2):
                pi = int(((paths[b] - pa[b, p])**2).sum((-1, -2)).argmin())
                for v in range(2):
                    vi = int(((speeds[b] - va[b, v])**2).sum(-1).argmin())
                    self.assertEqual(ta[b, p, v, 0, 0].item(), 100 * pi + vi)
        out = TrajPredModule(embed_dims=16, plan_config={'collision':
                                                         {}})(tf, None, ta, tm)
        self.assertEqual(out['traj_reg'].shape, (2, 4, 6, 2))
        out['traj_cls'].sum().backward()
        self.assertGreater(path_features.grad.abs().sum().item(), 0)
        self.assertGreater(speed_features.grad.abs().sum().item(), 0)

    def test_batch_specific_decode_and_invalid_fallback(self):
        result = dict(traj_reg=torch.arange(2 * 3 * 6 * 2).float().reshape(
            2, 3, 6, 2),
                      traj_reg_mask=torch.ones(2, 3, 6),
                      traj_cls=torch.tensor([[0., 8., 1.], [9., 0., 1.]]))
        final, _, indices, fallback = select_trajectory(result)
        self.assertEqual(indices.tolist(), [1, 0])
        self.assertFalse(fallback.any())
        self.assertFalse(torch.equal(final[0], final[1]))
        result['traj_reg_mask'][1] = 0
        final, _, _, fallback = select_trajectory(result)
        self.assertTrue(fallback[1])
        self.assertEqual(final[1].abs().sum().item(), 0)

    def test_collision_score_changes_ranking(self):
        result = dict(traj_reg=torch.zeros(1, 2, 6, 2),
                      traj_reg_mask=torch.ones(1, 2, 6),
                      traj_cls=torch.tensor([[4., 3.]]),
                      collision_cls=torch.tensor([[10., -10.]]))
        _, _, index, _ = select_trajectory(result)
        self.assertEqual(index.item(), 1)

    def test_nonfinite_plan_logits_rejected(self):
        result = dict(traj_reg=torch.zeros(1, 2, 6, 2),
                      traj_reg_mask=torch.ones(1, 2, 6),
                      traj_cls=torch.tensor([[float('nan'), 0.]]))
        with self.assertRaises(ValueError):
            select_trajectory(result)

    def test_sat_overlap_and_separation(self):
        a = rectangle_corners(torch.tensor([0., 0.]), torch.tensor(0.), 4., 2.)
        b = rectangle_corners(torch.tensor([1., 0.]),
                              torch.tensor(torch.pi / 2), 4., 2.)
        c = rectangle_corners(torch.tensor([20., 0.]), torch.tensor(0.), 4.,
                              2.)
        self.assertTrue(rectangles_overlap(a, b))
        self.assertFalse(rectangles_overlap(a, c))

    def test_collision_labels_missing_motion_not_safe(self):
        traj = torch.zeros(1, 2, 6, 2)
        traj[0, 1, :, 0] = 20
        data = dict(
            gt_bboxes_3d=[torch.tensor([[0., 0., 0., 4., 2., 1., 0.]])],
            gt_agent_fut_trajs=[torch.zeros(1, 12, 2)],
            gt_agent_fut_masks=[torch.ones(1, 12)])
        labels, weights = collision_targets(traj, torch.ones(1, 2, 6), data,
                                            4., 2.)
        self.assertEqual(labels.tolist(), [[1., 0.]])
        self.assertEqual(weights.tolist(), [[1., 1.]])
        data['gt_agent_fut_masks'][0][:] = 0
        labels, weights = collision_targets(traj, torch.ones(1, 2, 6), data,
                                            4., 2.)
        self.assertEqual(weights.sum().item(), 0.)
