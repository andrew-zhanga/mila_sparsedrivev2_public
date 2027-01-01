"""Project a separately supplied world-frame route into the current LiDAR frame.

This is a route-following adapter, not a route planner, localization system, or
vehicle controller. The route and pose must share the same externally maintained
world frame. Never construct a live route from future recorded ego poses.
"""
import numpy as np


class RouteTarget:
    def __init__(self, points, lookahead_m=30., max_distance_m=5.,
                 max_advance_m=50., max_backtrack_m=3., initial_progress_m=None,
                 min_heading_alignment=0.):
        points=np.asarray(points,dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points)<2 or not np.isfinite(points).all():
            raise ValueError('Route must contain at least two finite XYZ points in the pose world frame')
        values=np.asarray([lookahead_m,max_distance_m,max_advance_m,max_backtrack_m],dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError('Route lookahead, distance and progress limits must be finite and positive')
        if not np.isfinite(min_heading_alignment) or not -1 <= min_heading_alignment <= 1:
            raise ValueError('Minimum heading alignment must be between -1 and 1')
        delta=np.diff(points,axis=0); lengths=np.linalg.norm(delta[:,:2],axis=1)
        if np.any(lengths < 1e-4):
            raise ValueError('Route must not contain duplicate or vertical-only segments')
        self.points=points; self.delta=delta; self.lengths=lengths
        self.s=np.r_[0.,np.cumsum(lengths)]
        self.lookahead=float(lookahead_m); self.max_distance=float(max_distance_m)
        self.max_advance=float(max_advance_m); self.max_backtrack=float(max_backtrack_m)
        self.min_heading_alignment=float(min_heading_alignment)
        if initial_progress_m is not None and (not np.isfinite(initial_progress_m) or not 0<=initial_progress_m<=self.s[-1]):
            raise ValueError('Invalid initial route progress')
        self.initial_progress=initial_progress_m; self.progress=None

    def reset(self):
        self.progress=None

    def target(self, T_global):
        pose=np.asarray(T_global,dtype=np.float64)
        if pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1],atol=1e-5):
            raise ValueError('Expected finite homogeneous T_global')
        rot=pose[:3,:3]
        if not np.allclose(rot.T@rot,np.eye(3),atol=1e-3) or not np.isclose(np.linalg.det(rot),1.,atol=1e-3):
            raise ValueError('T_global must contain a rigid rotation')
        pos=pose[:2,3]; delta=self.delta[:,:2]
        u=np.clip(((pos-self.points[:-1,:2])*delta).sum(1)/(self.lengths**2),0.,1.)
        route_s=self.s[:-1]+u*self.lengths
        origin=self.progress if self.progress is not None else self.initial_progress
        allowed=np.ones(len(u),dtype=bool)
        if origin is not None:
            allowed=(route_s>=origin-self.max_backtrack)&(route_s<=origin+self.max_advance)
        d=np.linalg.norm(self.points[:-1,:2]+u[:,None]*delta-pos,axis=1)
        d[~allowed]=np.inf
        idx=int(np.argmin(d))
        if not np.isfinite(d[idx]) or d[idx]>self.max_distance:
            raise ValueError('Current pose is too far from the permitted route segment')
        # First projection at a junction/loop can be ambiguous. Fail closed unless
        # the caller supplies an initial progress, rather than silently pick a branch.
        near=np.flatnonzero(allowed & (d <= min(self.max_distance,d[idx]+.25)))
        if origin is None and np.any(np.abs(route_s[near]-route_s[idx]) > self.lookahead):
            raise ValueError('Ambiguous route position; provide initial_progress_m')
        forward=rot[:2,1]
        forward_norm=np.linalg.norm(forward)
        if forward_norm < 1e-6:
            raise ValueError('Pose forward axis has no horizontal direction')
        alignment=float(np.dot(forward/forward_norm,delta[idx]/self.lengths[idx]))
        if alignment < self.min_heading_alignment - 1e-7:
            raise ValueError('Route direction disagrees with the current heading')
        progress=float(route_s[idx])
        if self.progress is not None:
            progress=max(self.progress,progress)
        goal=progress+self.lookahead
        if goal>self.s[-1]:
            raise ValueError('Insufficient route remaining for requested lookahead')
        j=min(int(np.searchsorted(self.s,goal,side='right')-1),len(self.lengths)-1)
        point=self.points[j]+self.delta[j]*((goal-self.s[j])/self.lengths[j])
        local=rot.T@(point-pose[:3,3])
        self.progress=progress
        return local[:2].astype(np.float32),dict(route_progress_m=progress,route_distance_m=float(d[idx]),route_goal_m=goal,route_heading_alignment=alignment)
