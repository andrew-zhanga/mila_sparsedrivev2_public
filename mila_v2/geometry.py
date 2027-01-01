"""Model-frame path/velocity factorization. Coordinates: x right, y forward, metres."""
import numpy as np


def valid_prefix(mask):
    """A missing future invalidates subsequent points; never interpolate across a gap."""
    return np.logical_and.accumulate(np.asarray(mask, dtype=bool))


def factorize(displacements,
              mask,
              dt=0.5,
              path_points=15,
              path_interval=1.0,
              path_positions=None,
              path_mask=None):
    increments = np.asarray(displacements, dtype=np.float64)
    if increments.ndim != 2 or increments.shape[1] != 2:
        raise ValueError(
            'Ego futures must have shape [T,2] and contain displacements, not positions'
        )
    m = valid_prefix(mask)
    if m.shape != increments.shape[:
                                   1] or dt <= 0 or path_interval <= 0 or path_points < 1:
        raise ValueError('Invalid future mask or sampling parameters')
    if not np.isfinite(increments[m]).all():
        raise ValueError('Nonfinite valid future displacement')
    increments = np.where(m[:, None], increments, 0)
    positions = np.cumsum(increments, axis=0)
    speed = np.linalg.norm(increments, axis=-1) / dt
    if path_positions is None:
        pp, pm = positions, m
    else:
        pp = np.asarray(path_positions, dtype=np.float64)
        pm = valid_prefix(path_mask)
        if pp.ndim != 2 or pp.shape[1] != 2 or pm.shape != pp.shape[:1]:
            raise ValueError('Long path positions/mask shapes disagree')
    p = np.concatenate([np.zeros((1, 2)), pp[pm]], axis=0)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite path position')
    distance = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    # Keep the first position at each distance: stationary samples do not define new geometry.
    unique = np.r_[True, np.diff(distance) > 1e-7]
    distance, p = distance[unique], p[unique]
    queries = np.arange(1, path_points + 1) * path_interval
    path = np.stack([np.interp(queries, distance, p[:, c]) for c in range(2)],
                    axis=-1)
    return dict(gt_lat=path.astype('float32'),
                gt_lat_mask=(queries <= distance[-1] + 1e-6).astype('float32'),
                gt_lon=speed.astype('float32'),
                gt_lon_mask=m.astype('float32'),
                gt_traj=positions.astype('float32'),
                gt_traj_mask=m.astype('float32'))


def compose(paths, speeds, dt=0.5):
    """Compose [P,S,2] and [V,T] into [P,V,T,2] plus a coverage mask.

    Positions beyond a path's length are marked invalid, rather than extrapolated.
    """
    paths, speeds = np.asarray(paths,
                               dtype=np.float64), np.asarray(speeds,
                                                             dtype=np.float64)
    if paths.ndim != 3 or paths.shape[-1] != 2 or speeds.ndim != 2 or dt <= 0:
        raise ValueError('Expected paths [P,S,2], speeds [V,T], positive dt')
    if not np.isfinite(paths).all() or not np.isfinite(speeds).all() or np.any(
            speeds < 0):
        raise ValueError('Vocabulary must be finite with nonnegative speeds')
    positions = np.empty((len(paths), len(speeds), speeds.shape[1], 2),
                         dtype='float32')
    mask = np.zeros(positions.shape[:-1], dtype=bool)
    travel = speeds.cumsum(axis=-1) * dt
    for i, path in enumerate(paths):
        path = np.vstack([np.zeros((1, 2)), path])
        arc = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        unique = np.r_[True, np.diff(arc) > 1e-7]
        arc, path = arc[unique], path[unique]
        for c in range(2):
            positions[i, ..., c] = np.interp(travel, arc, path[:, c])
        mask[i] = travel <= arc[-1] + 1e-6
    return positions, mask


def masked_kmeans(samples, count, seed=0, iterations=100):
    """Deterministic numpy K-means for already fully valid training samples."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim < 2 or not np.isfinite(x).all() or count < 1 or len(x) < count:
        raise ValueError(
            'Not enough finite training samples for requested vocabulary size')
    shape = x.shape[1:]
    x = x.reshape(len(x), -1)
    unique = np.unique(x, axis=0)
    if len(unique) < count:
        raise ValueError(
            'Requested more clusters than distinct training samples')
    rng = np.random.default_rng(seed)
    centers = unique[rng.choice(len(unique), count, replace=False)].copy()
    for _ in range(iterations):
        assignments = np.empty(len(x), dtype=np.int64)
        for start in range(0, len(x), 1024):
            chunk = x[start:start + 1024]
            # Squared Euclidean distances without a (batch, centers, dimensions)
            # temporary, which can otherwise consume hundreds of MB per batch.
            d = (np.sum(chunk * chunk, axis=1)[:, None] +
                 np.sum(centers * centers, axis=1)[None, :] -
                 2 * chunk @ centers.T)
            assignments[start:start + len(chunk)] = d.argmin(-1)
        new = np.stack([
            x[assignments == i].mean(0) if np.any(
                assignments == i) else centers[i] for i in range(count)
        ])
        if np.allclose(centers, new, atol=1e-6):
            centers = new
            break
        centers = new
    return centers.reshape((count, ) + shape).astype('float32')
