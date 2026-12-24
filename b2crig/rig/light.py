"""How much of each splat the outside of the subject shows: front-to-back compositing from views all around it.

b2ctrain's evidence totals a splat's weight over given photographs; telling a splat that was seen from one that never was
needs the best share of any pixel it gets, and needs no photographs.
"""
from __future__ import annotations

import numpy as np
import torch

from ..cameras import circular_orbit
from ..face import splats as S

WIDTH, HEIGHT, RADIUS = 900, 1300, 3.2
ORBITS = ((-15.0, 0.0), (8.0, 11.0), (35.0, 0.0))   # elevation, first azimuth; degrees
PER_ORBIT = 16
FRAGMENTS = 8_000_000                                # composited at once: about 1 GB
BLUR, CUTOFF, MAX_EXTENT = 0.3, 3.0, 400.0           # px^2 of antialiasing, sigmas, px
OPAQUE = 0.003                                       # a pixel this little open takes no more colour


def seen(f: dict, groups: np.ndarray | None = None):
    """[N] the best share of a pixel each splat gets in any view, 0..1. With `groups` [N] (a small int per splat) also
    the colour seen at each splat where its own group fills the pixel, [N, 3], and where that was seen at all, [N] bool."""
    X, C, _ = S.moments(f)
    opacity = 1 / (1 + np.exp(-f["opacity"].astype(float)))
    lo, hi = np.percentile(X, 0.5, 0), np.percentile(X, 99.5, 0)
    focal = HEIGHT * 0.92 * (RADIUS - 0.5) / (hi - lo)[1]
    paint = None
    if groups is not None:   # a second image in one flat colour per group tells whose pixel it is
        codes = np.random.default_rng(1).permutation(np.stack(np.meshgrid(*[np.linspace(0, 1, 4)] * 3), -1).reshape(-1, 3))
        paint = np.c_[S.rgb(f).clip(0, 1), codes[groups]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ten = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=dev)
    X, C, opacity, paint = ten(X), ten(C), ten(opacity).float(), None if paint is None else ten(paint).float()
    best = torch.zeros(len(X), device=dev)
    weight, colour = torch.zeros(len(X), dtype=torch.float64, device=dev), torch.zeros(len(X), 3, dtype=torch.float64, device=dev)
    for elevation, first in ORBITS:
        for i in range(PER_ORBIT):
            R, t = circular_orbit((lo + hi) / 2, RADIUS, elevation, 1, first + 360.0 / PER_ORBIT * i, 0.0)[0]
            uv, cov, z = _project(X, C, ten(R), ten(t), focal)
            order = torch.argsort(z, stable=True)
            share, image = _composite(uv[order], cov[order], opacity[order], None if paint is None else paint[order])
            best[order] = torch.maximum(best[order], share)
            if paint is None:
                continue
            at = uv[order].long()
            px = image[at[:, 1].clamp(0, HEIGHT - 1), at[:, 0].clamp(0, WIDTH - 1)]
            own = (px[:, 3:6] - paint[order, 3:]).abs().amax(1) < 0.12
            w = (share * (px[:, 6] > 0.97) * own * (share > 0.2)) ** 2
            weight[order] += w
            colour[order] += w[:, None] * px[:, :3]
    best = best.cpu().numpy().astype(float)
    if dev == "cuda":
        torch.cuda.empty_cache()   # b2ctrain, another process, usually runs next
    if paint is None:
        return best
    return best, (colour / weight.clamp(min=1e-9)[:, None]).cpu().numpy(), (weight > 0.03).cpu().numpy()


def _project(X, C, R, t, focal):
    q = (X - t) @ R
    z = -q[:, 2]
    J = torch.zeros(len(q), 2, 3, dtype=q.dtype, device=q.device)
    J[:, 0, 0], J[:, 0, 2] = focal / z, focal * q[:, 0] / z ** 2
    J[:, 1, 1], J[:, 1, 2] = -focal / z, -focal * q[:, 1] / z ** 2
    uv = torch.stack([WIDTH / 2 + focal * q[:, 0] / z, HEIGHT / 2 - focal * q[:, 1] / z], 1)
    J = J @ R.T
    return uv, J @ C @ J.transpose(1, 2), z


def _composite(uv, cov, opacity, paint):
    """Splats given front to back. -> the best share of a pixel each gets, and the image [H, W, channels + alpha]"""
    dev, uv, cov, o = uv.device, uv.float(), cov.float(), opacity
    u, v = uv.T
    a, b, c = cov[:, 0, 0] + BLUR, cov[:, 0, 1], cov[:, 1, 1] + BLUR
    det = a * c - b * b
    rx, ry = CUTOFF * a.sqrt(), CUTOFF * c.sqrt()
    ok = (det > 1e-9) & (rx <= MAX_EXTENT) & (ry <= MAX_EXTENT)
    x0, x1 = (u - rx).long().clamp(min=0), (u + rx + 1).long().clamp(max=WIDTH - 1)
    y0, y1 = (v - ry).long().clamp(min=0), (v + ry + 1).long().clamp(max=HEIGHT - 1)
    w, h = (x1 - x0 + 1).clamp(min=0) * ok, (y1 - y0 + 1).clamp(min=0) * ok
    best = torch.zeros(len(u), device=dev)
    image = None if paint is None else torch.zeros(HEIGHT * WIDTH, paint.shape[1] + 1, device=dev)
    # whole rows at a time, so that every pixel's splats are together
    rows = torch.zeros(HEIGHT + 1, dtype=torch.long, device=dev)
    some = (w > 0) & (h > 0)
    rows.index_add_(0, y0[some], w[some])
    rows.index_add_(0, y1[some] + 1, -w[some])
    filled = rows.cumsum(0)[:HEIGHT].cumsum(0).cpu().numpy()
    cuts = np.searchsorted(filled, np.arange(FRAGMENTS, filled[-1], FRAGMENTS))
    for top, bottom in zip([0, *(cuts + 1)], [*(cuts + 1), HEIGHT]):
        ya, yb = y0.clamp(min=int(top)), y1.clamp(max=int(bottom) - 1)
        k = torch.nonzero(some & (yb >= ya))[:, 0]
        n = w[k] * (yb[k] - ya[k] + 1)
        if not len(n):
            continue
        i = torch.repeat_interleave(k, n)
        j = torch.arange(len(i), device=dev) - torch.repeat_interleave(n.cumsum(0) - n, n)
        x, y = x0[i] + j % w[i], ya[i] + j // w[i]
        dx, dy = x + 0.5 - u[i], y + 0.5 - v[i]
        e = (c[i] * dx * dx - 2 * b[i] * dx * dy + a[i] * dy * dy) / det[i]
        keep = e <= CUTOFF ** 2
        if not keep.any():
            continue
        i, g, pixel = i[keep], torch.exp(-0.5 * e[keep]), (y * WIDTH + x)[keep]
        pixel, by_pixel = torch.sort(pixel, stable=True)   # stays front to back within a pixel
        i, g = i[by_pixel], g[by_pixel]
        alpha = o[i] * g
        through = torch.cat([torch.zeros(1, dtype=torch.float64, device=dev), torch.log1p(-alpha.double()).cumsum(0)[:-1]])
        starts = torch.ones(len(pixel), dtype=torch.bool, device=dev)
        starts[1:] = pixel[1:] != pixel[:-1]
        open_ = torch.exp(through - through[starts][starts.cumsum(0) - 1]).float()
        best.scatter_reduce_(0, i, g * open_, "amax")
        if image is not None:
            share = alpha * open_ * (open_ >= OPAQUE)
            image.index_add_(0, pixel, torch.cat([paint[i], torch.ones_like(share)[:, None]], 1) * share[:, None])
    return best, None if image is None else image.reshape(HEIGHT, WIDTH, -1)
