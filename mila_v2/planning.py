"""Torch-only V2 supervision and decoding used by the registered MiLa head."""
import torch
from torch import nn
import torch.nn.functional as F


def distance_targets(anchors, target, mask):
    """Masked mean distance and valid-sample weights, including all-invalid futures."""
    mask = mask.to(anchors.dtype)
    target = torch.where(
        mask.bool()[..., None], target,
        torch.zeros_like(target)) if target.ndim == 3 else torch.where(
            mask.bool(), target, torch.zeros_like(target))
    if anchors.ndim == 4:
        distance = torch.linalg.vector_norm(anchors - target[:, None], dim=-1)
    else:
        distance = (anchors - target[:, None]).abs()
    count = mask.sum(-1, keepdim=True)
    distance = (distance * mask[:, None]).sum(-1) / count.clamp_min(1)
    return distance, (count > 0).to(anchors.dtype)


class ClassificationLoss(nn.Module):
    """CPU/CUDA focal classification; no dependency on MMCV's compiled focal op."""

    def __init__(self, loss_type='IndiceFocalv2', gamma=2., alpha=.25):
        super().__init__()
        if loss_type not in ('IndiceFocalv2', 'BCE'):
            raise ValueError(
                'Only index focal and BCE are used by the MiLa V13 configuration'
            )
        self.loss_type, self.gamma, self.alpha = loss_type, gamma, alpha

    def forward(self, pred, label, weight=1.):
        if self.loss_type == 'IndiceFocalv2':
            target = F.one_hot(label.long(),
                               num_classes=pred.shape[-1]).to(pred.dtype)
            p = pred.sigmoid()
            pt = target * p + (1 - target) * (1 - p)
            alpha = target * self.alpha + (1 - target) * (1 - self.alpha)
            loss = F.binary_cross_entropy_with_logits(
                pred, target, reduction='none') * alpha * (1 - pt).pow(
                    self.gamma)
        else:
            loss = F.binary_cross_entropy_with_logits(pred,
                                                      label.to(pred.dtype),
                                                      reduction='none')
        return (loss * weight).mean()


def select_trajectory(result, collision_weight=1.0):
    """Batch-safe selection. All six points must be covered; otherwise return a stop.

    Predicted collision scores affect ranking, and do not certify collision freedom.
    """
    trajectories = result['traj_reg']
    for key in ('traj_reg', 'traj_cls', 'collision_cls'):
        if key in result and not torch.isfinite(result[key]).all():
            raise ValueError('Nonfinite planner output: ' + key)
    valid = result['traj_reg_mask'].bool().all(-1)
    scores = F.logsigmoid(result['traj_cls'])
    if 'collision_cls' in result:
        scores = scores + collision_weight * F.logsigmoid(
            -result['collision_cls'])
    scores = scores.masked_fill(~valid, -torch.inf)
    indices = scores.argmax(-1)
    batch = torch.arange(len(trajectories), device=trajectories.device)
    selected = trajectories[batch, indices]
    no_valid = ~valid.any(-1)
    selected = torch.where(no_valid[:, None, None], torch.zeros_like(selected),
                           selected)
    return selected, scores, indices, no_valid


def rectangle_corners(center, yaw, length, width):
    """Rectangle dimensions follow the heading (length) and its perpendicular (width)."""
    template = center.new_tensor([[.5, .5], [.5, -.5], [-.5, -.5], [-.5, .5]])
    size = torch.stack([
        torch.as_tensor(length, device=center.device, dtype=center.dtype),
        torch.as_tensor(width, device=center.device, dtype=center.dtype)
    ], -1)
    points = template * size.unsqueeze(-2)
    cos, sin = yaw.cos(), yaw.sin()
    rot = torch.stack(
        [torch.stack([cos, -sin], -1),
         torch.stack([sin, cos], -1)], -2)
    return points @ rot.transpose(-1, -2) + center.unsqueeze(-2)


def rectangles_overlap(a, b):
    """Separating-axis test, broadcast over leading dimensions; touching counts as overlap."""
    a, b = torch.broadcast_tensors(a, b)
    edges_a, edges_b = a.roll(-1, dims=-2) - a, b.roll(-1, dims=-2) - b
    edges = torch.cat([edges_a[..., :2, :], edges_b[..., :2, :]], -2)
    axes = torch.stack([-edges[..., 1], edges[..., 0]], -1)
    aa = (a.unsqueeze(-2) * axes.unsqueeze(-3)).sum(-1)
    bb = (b.unsqueeze(-2) * axes.unsqueeze(-3)).sum(-1)
    return ((aa.amax(-2) >= bb.amin(-2)) &
            (bb.amax(-2) >= aa.amin(-2))).all(-1)


@torch.no_grad()
def collision_targets(trajectories,
                      trajectory_mask,
                      data,
                      ego_length,
                      ego_width,
                      ego_center_forward=0.,
                      margin=0.,
                      candidate_chunk=64):
    """Per-candidate labels and observation weights from MiLa GT tracks.

    GT boxes use [x,y,z,length,width,height,yaw,...]. Agent futures are increments
    at 0.5 s in the current model frame. Missing track futures are not labeled safe.
    """
    batch_size, candidates, steps, _ = trajectories.shape
    labels = trajectories.new_zeros((batch_size, candidates))
    weights = trajectories.new_zeros((batch_size, candidates))
    for b in range(batch_size):
        boxes = data['gt_bboxes_3d'][b]
        futures = data['gt_agent_fut_trajs'][b]
        masks = data['gt_agent_fut_masks'][b]
        if hasattr(boxes, 'tensor'):
            boxes = boxes.tensor
        boxes = boxes.to(trajectories)
        futures, masks = futures.to(trajectories), masks.to(
            trajectories.device).bool()
        if futures.shape[1] < steps or masks.shape[1] < steps:
            raise ValueError('Agent futures do not cover planning horizon')
        if len(boxes) != len(futures):
            raise ValueError('GT boxes and futures are misaligned')
        if not len(boxes):
            weights[b] = trajectory_mask[b].bool().all(-1)
            continue
        # Prefix validity prevents unknown intermediate motion being treated as known.
        masks = masks[:, :steps].long().cumprod(-1).bool()
        pos = boxes[:, None, :2] + futures[:, :steps].cumsum(1)
        agent = rectangle_corners(pos, boxes[:, None,
                                             6], boxes[:, None, 3] + margin,
                                  boxes[:, None, 4] + margin)
        for start in range(0, candidates, candidate_chunk):
            traj = trajectories[b, start:start + candidate_chunk]
            delta = torch.diff(torch.cat([torch.zeros_like(traj[:, :1]), traj],
                                         1),
                               dim=1)
            yaw = torch.atan2(delta[..., 1], delta[..., 0])
            stationary = torch.linalg.vector_norm(delta, dim=-1) < 1e-5
            # Keep the last observed heading when a trajectory comes to a stop.
            yaw[:, 0] = torch.where(stationary[:, 0],
                                    yaw.new_tensor(torch.pi / 2), yaw[:, 0])
            for t in range(1, steps):
                yaw[:, t] = torch.where(stationary[:, t], yaw[:, t - 1],
                                        yaw[:, t])
            center = traj + ego_center_forward * torch.stack(
                [yaw.cos(), yaw.sin()], -1)
            ego = rectangle_corners(center, yaw, ego_length + margin,
                                    ego_width + margin)
            col = rectangles_overlap(ego[:, None], agent[None])
            valid = trajectory_mask[b, start:start + len(traj)].bool()
            col = (col & masks[None] & valid[:, None]).any(-1).any(-1)
            fully_observed = masks.all()
            labels[b, start:start + len(traj)] = col.to(labels.dtype)
            # Observed collisions are positive even if another track is unobserved.
            weights[b, start:start + len(traj)] = (valid.all(-1) &
                                                   (col | fully_observed)).to(
                                                       weights.dtype)
    return labels, weights
