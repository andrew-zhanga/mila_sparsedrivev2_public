"""V13 factorized-scoring blocks ported from SparseDriveV2 (MIT)."""
import torch
from torch import nn
from torch.nn import Linear
import math


def linear_relu_ln(embed_dims, in_loops, out_loops, input_dims=None):
    input_dims = embed_dims if input_dims is None else input_dims
    layers = []
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers.extend(
                [Linear(input_dims, embed_dims),
                 nn.ReLU(inplace=True)])
            input_dims = embed_dims
        layers.append(nn.LayerNorm(embed_dims))
    return layers


def bias_init_with_prob(prob):
    return -math.log((1 - prob) / prob)


class MotionPredModule(nn.Module):

    def __init__(
        self,
        embed_dims=256,
        fut_ts=12,
        fut_mode=6,
    ):
        super(MotionPredModule, self).__init__()
        self.embed_dims = embed_dims
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode

        self.motion_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            Linear(embed_dims, 1),
        )
        self.motion_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, fut_ts * 2),
        )

    def init_weight(self):
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.motion_cls_branch[-1].bias, bias_init)

    def forward(
        self,
        motion_query,
    ):
        bs, num_anchor = motion_query.shape[:2]
        motion_cls = self.motion_cls_branch(motion_query).squeeze(-1)
        motion_reg = self.motion_reg_branch(motion_query).reshape(
            bs, num_anchor, self.fut_mode, self.fut_ts, 2)
        return motion_cls, motion_reg


class LatLonPredModuleV13(nn.Module):

    def __init__(
        self,
        embed_dims=256,
        plan_config=None,
        filter_mode="score",
    ):
        super(LatLonPredModuleV13, self).__init__()
        self.embed_dims = embed_dims
        self.plan_config = plan_config
        self.filter_mode = filter_mode
        if filter_mode != 'score':
            raise ValueError('MiLa V2 supports score-based filtering only')
        self.lat_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            Linear(embed_dims, 1),
        )
        self.lon_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            Linear(embed_dims, 1),
        )

    def init_weight(self):
        bias_init = bias_init_with_prob(0.02)
        nn.init.constant_(self.lat_cls_branch[-1].bias, bias_init)
        nn.init.constant_(self.lon_cls_branch[-1].bias, bias_init)

    def forward(
        self,
        path_embed,
        vel_embed,
        path_vocab,
        vel_vocab,
        traj_vocab,
        traj_mask,
        filter_num,
    ):
        num_path = path_embed.shape[1]
        num_vel = vel_embed.shape[1]

        path_scores = self.lat_cls_branch(path_embed).squeeze(-1)
        vel_scores = self.lon_cls_branch(vel_embed).squeeze(-1)

        filter_traj_vocab = traj_vocab.clone()
        filter_traj_mask = traj_mask.clone()

        if num_path > filter_num[0]:
            topk_path_scores, topk_path_indices = torch.topk(path_scores,
                                                             filter_num[0],
                                                             dim=1)
            filter_path_embed = torch.gather(
                path_embed, 1,
                topk_path_indices.unsqueeze(-1).expand(-1, -1,
                                                       path_embed.shape[-1]))
            filter_path_vocab = torch.gather(
                path_vocab, 1,
                topk_path_indices.unsqueeze(-1).unsqueeze(-1).expand(
                    -1, -1, path_vocab.shape[-2], path_vocab.shape[-1]))
            filter_traj_vocab = torch.gather(
                filter_traj_vocab, 1,
                topk_path_indices[:, :, None, None,
                                  None].expand(-1, -1,
                                               filter_traj_vocab.shape[-3],
                                               filter_traj_vocab.shape[-2],
                                               filter_traj_vocab.shape[-1]))
            filter_traj_mask = torch.gather(
                filter_traj_mask, 1,
                topk_path_indices[:, :, None,
                                  None].expand(-1, -1,
                                               filter_traj_mask.shape[-2],
                                               filter_traj_mask.shape[-1]))
        else:
            filter_path_embed = path_embed
            filter_path_vocab = path_vocab

        if num_vel > filter_num[1]:
            topk_vel_scores, topk_vel_indices = torch.topk(vel_scores,
                                                           filter_num[1],
                                                           dim=1)
            filter_vel_embed = torch.gather(
                vel_embed, 1,
                topk_vel_indices.unsqueeze(-1).expand(-1, -1,
                                                      vel_embed.shape[-1]))
            filter_vel_vocab = torch.gather(
                vel_vocab, 1,
                topk_vel_indices.unsqueeze(-1).expand(-1, -1,
                                                      vel_vocab.shape[-1]))
            filter_traj_vocab = torch.gather(
                filter_traj_vocab, 2,
                topk_vel_indices[:, None, :, None,
                                 None].expand(-1, filter_traj_vocab.shape[-4],
                                              -1, filter_traj_vocab.shape[-2],
                                              filter_traj_vocab.shape[-1]))
            filter_traj_mask = torch.gather(
                filter_traj_mask, 2,
                topk_vel_indices[:, None, :,
                                 None].expand(-1, filter_traj_mask.shape[-3],
                                              -1, filter_traj_mask.shape[-1]))
        else:
            filter_vel_embed = vel_embed
            filter_vel_vocab = vel_vocab

        traj_embed = filter_path_embed.unsqueeze(
            2) + filter_vel_embed.unsqueeze(1)
        traj_embed = traj_embed.flatten(1, 2)

        return (
            filter_path_embed,
            filter_vel_embed,
            filter_path_vocab,
            filter_vel_vocab,
            path_scores,
            vel_scores,
            traj_embed,
            filter_traj_vocab,
            filter_traj_mask,
        )


class TrajPredModule(nn.Module):

    def __init__(
        self,
        embed_dims=256,
        plan_config=None,
    ):
        super(TrajPredModule, self).__init__()
        self.embed_dims = embed_dims
        self.plan_config = plan_config
        self.traj_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            Linear(embed_dims, 1),
        )
        if "collision" in self.plan_config:
            self.collision_cls_branch = nn.Sequential(
                *linear_relu_ln(embed_dims, 2, 2),
                Linear(embed_dims, 1),
            )
        if "point_collision" in self.plan_config:
            self.point_collision_cls_branch = nn.Sequential(
                *linear_relu_ln(embed_dims, 2, 2),
                Linear(embed_dims, 1),
            )

    def init_weight(self):
        bias_init = bias_init_with_prob(0.02)
        nn.init.constant_(self.traj_cls_branch[-1].bias, bias_init)
        if "collision" in self.plan_config:
            nn.init.constant_(self.collision_cls_branch[-1].bias, bias_init)
        if "point_collision" in self.plan_config:
            nn.init.constant_(self.point_collision_cls_branch[-1].bias,
                              bias_init)

    def forward(
        self,
        traj_query,
        traj_point_query,
        traj_anchor,
        traj_anchor_mask,
    ):
        output = {}
        traj_cls = self.traj_cls_branch(traj_query).squeeze(-1)
        output["traj_cls"] = traj_cls
        output["traj_reg"] = traj_anchor.flatten(1, 2)
        output["traj_reg_mask"] = traj_anchor_mask.flatten(1, 2)

        if "collision" in self.plan_config:
            collision_cls = self.collision_cls_branch(traj_query).squeeze(-1)
            output["collision_cls"] = collision_cls

        if "point_collision" in self.plan_config:
            point_collision_cls = self.point_collision_cls_branch(
                traj_point_query).squeeze(-1)
            output["point_collision_cls"] = point_collision_cls

        return output
