import numpy as np

def fake_infos():
    infos = []
    for t in range(40):
        infos.append(
            dict(token='drive_' + str(t),
                 scene_token='drive',
                 timestamp=t * 100000,
                 cams={'cam' + str(i): {}
                       for i in range(7)},
                 gt_ego_fut_trajs=np.tile([0., 1.], (6, 1)),
                 gt_ego_fut_masks=np.ones(6),
                 ego2global_rotation=[1, 0, 0, 0],
                 ego2global_translation=[0, t * .2, 0],
                 lidar2ego_rotation=[1, 0, 0, 0],
                 lidar2ego_translation=[0, 0, 0]))
    return dict(infos=infos, metadata={})
