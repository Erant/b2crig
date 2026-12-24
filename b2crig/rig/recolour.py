"""Splats whose colour no training view ever settled, given one that fits what is seen of the same thing.

A pose uncovers what the capture's pose hid: under the hair, inside the closed armpit, behind the lips. Colours there are
whatever cancelled out at rest. What a splat belongs to comes from its Sapiens2 tag, and the colours of that tag from
where it is in plain view, so nothing here names a colour, a garment or a subject.

    crumbs         loose clusters off the body are dropped
    by_tag         unseen, odd, stained and hair-covered splats, and the inside of the mouth
    behind_arms    what only shows once the arm (or the body beside it) is out of the way, by armpit.Sides
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..face import splats as S
from ..io.splat import GOLIATH
from .light import seen

RIGHT_TO_LEFT = {14: 5, 15: 6, 16: 7, 17: 8, 18: 9, 19: 10, 20: 11, 21: 12}   # both sides share a palette
APPAREL, EYEGLASS, HAIR, TORSO, UPPER = 1, 2, 4, 22, 23
SKIN = (3, 5, 6, 7, 8, 11, 12, 22)
BODY_SKIN = (5, 6, 7, 11, 22)                       # beside the armpit
RIG_LABELS = (0, *range(24, 32))                    # the face rig's own parts, coloured by its refit
MOUTH = (24, 25, 26, 27, 28)
WELL_SEEN, SEEN = 0.6, 0.3                          # best share of a pixel (light.seen)
MIN_REFERENCES = 200


def tags(f: dict) -> np.ndarray:
    return np.rint(f["seg_label"]).astype(int)


def lab(rgb: np.ndarray) -> np.ndarray:
    """[N, 3] sRGB 0..1 -> CIELAB (D65)."""
    c = np.clip(rgb, 0, 1)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    t = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * t[:, 1] - 16, 500 * (t[:, 0] - t[:, 1]), 200 * (t[:, 1] - t[:, 2])], 1)


def _ramp(x, lo, hi):
    """0 at `lo`, 1 at `hi` (either way round)."""
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _blend(f: dict, target: np.ndarray, w: np.ndarray) -> dict:
    """Base colours moved by `w` [N] to `target`; what varies with the view fades as much."""
    out = {k: v.copy() for k, v in f.items()}
    S.set_rgb(out, w[:, None] * target + (1 - w[:, None]) * S.rgb(f))
    for k in S.rest_keys(f):
        out[k] = (f[k] * (1 - w)).astype(np.float32)
    return out


# --- crumbs ---
def crumbs(f: dict, body_verts: np.ndarray, log=print) -> dict:
    """Without the small clusters off the body. Beside a garment a cluster is part of it, and what hangs loose by nature
    (hair, apparel) only counts when it is far."""
    X = S.xyz(f)
    hangs = np.isin(tags(f), (APPAREL, EYEGLASS, HAIR))
    off = cKDTree(body_verts).query(X)[0]

    def cluster_size(reach):
        p = cKDTree(X).query_pairs(reach, output_type="ndarray")
        c = connected_components(coo_matrix((np.ones(len(p)), p.T), (len(X), len(X))))[1]
        return np.bincount(c)[c]

    small = cluster_size(0.005) < 30
    gap = cKDTree(X[~small]).query(X)[0]
    drop = ((cluster_size(0.008) < 400) & (off > 0.02) & (gap > 0.008)) | (small & (off > 0.03) & (gap > 0.012) & ~hangs)
    log(f"recolour: {int(drop.sum())} loose splats of {len(X)} dropped")
    return S.take(f, ~drop)


# --- by tag ---
class _Palettes:
    """What is seen of each tag: reference splats, and how far a colour is from the tag's palette."""

    def __init__(self, X, tag, own, raw, light, appearance, pure):
        self.raw, self.light, self.lab, self.rng = raw, light, lab(appearance), np.random.default_rng(0)
        self.ref, self._distance = {}, {}
        for t in np.unique(tag[~own]):
            a = np.nonzero((tag == t) & (light > SEEN) & pure)[0]
            if len(a) >= MIN_REFERENCES:
                self.ref[t] = a
        self.trees = {t: cKDTree(X[a]) for t, a in self.ref.items()}

    def references(self, t) -> np.ndarray | None:
        """A tag too little seen borrows, if it is skin, from other skin."""
        if t in self.ref:
            return self.ref[t]
        skin = [self.ref[k] for k in SKIN if k in self.ref] if t in SKIN else []
        return np.concatenate(skin) if skin else None

    def distance(self, t, colours: np.ndarray) -> np.ndarray:
        """1 = as far out as the well seen splats of the tag themselves reach. A splat's own colour strays further than
        what several of them add up to, so the reach is measured on those."""
        if t not in self._distance:
            a = self.references(t)
            tree = cKDTree(self.lab[self.rng.choice(a, min(6000, len(a)), False)])
            k = max(3, int(0.02 * tree.n))
            query = lambda q: tree.query(q, k=[k], workers=-1)[0][:, 0]
            clear = a[self.light[a] > WELL_SEEN]
            reach = np.percentile(query(self.raw[clear if len(clear) > 100 else a]), 80)
            self._distance[t] = query, np.clip(reach, 6, 30)
        query, reach = self._distance[t]
        return query(colours) / reach


def by_tag(f: dict, log=print) -> dict:
    """A splat is corrected, more the clearer the case, when it is
        unseen     hardly any light from it reaches a view
        odd        half hidden, and unlike what is seen of its tag around it by that neighbourhood's own spread
        strand     hair, which moves, outside the hair's palette or tint: at rest such strands only cancel each other
        stained    outside its own tag's palette but inside that of another tag that touches it there
        covered    in view only once hair and headwear are away: it takes the tag's colour where nothing covers it
        mouth      unlike its neighbours in the lips' inside, teeth, gums or lining, which no view checked
    Its new colour is a mean of the seen ones nearby, those closest to its own first, so a print stays a print."""
    X, tag = S.xyz(f), tags(f)
    pair = np.array([RIGHT_TO_LEFT.get(t, t) for t in tag])
    own = np.isin(tag, RIG_LABELS)
    opacity = 1 / (1 + np.exp(-f["opacity"].astype(float)))
    rgb = S.rgb(f).astype(float)
    L = lab(rgb)
    sheen = np.sqrt(sum(f[k].astype(float) ** 2 for k in S.rest_keys(f)))
    light, appearance, pure = seen(f, pair)
    P = _Palettes(X, pair, own, L, light, appearance, pure)
    W, T, count = np.zeros(len(X)), rgb.copy(), {}

    def put(i, w, a, k=24, blind=None, last=False):
        """Splats `i` by `w` towards the colours seen at `a`; `blind`: the share to which their own colour says nothing."""
        d, j = P_tree(a).query(X[i], k=min(k, len(a)), workers=-1)
        N = P.lab[a][j]
        m = np.median(N, 1)
        spread = np.maximum(np.median(np.linalg.norm(N - m[:, None], axis=2), 1), 2.5)
        own_colour = L[i] if blind is None else L[i] + blind[:, None] * (m - L[i])
        e = -(d / np.maximum(d[:, -1:], 1e-6)) ** 2 * 2 - ((N - own_colour[:, None]) ** 2).sum(2) / (2 * spread[:, None] ** 2)
        e = np.exp(e - e.max(1, keepdims=True))
        c = (e[..., None] * appearance[a][j]).sum(1) / e.sum(1)[:, None]
        up = (w > 0.05) if last else w > W[i]
        q = w[:, None] if last else 1
        T[i[up]] = (q * c + (1 - q) * T[i])[up]
        W[i[up]] = np.maximum(w, W[i])[up]

    P_tree = lambda a: cKDTree(X[a])
    for t in np.unique(pair[~own]):   # unseen, odd, strand
        a = P.references(t)
        b = np.nonzero((pair == t) & ~own & ((light < 0.5) | (t == HAIR)))[0]
        if a is None or not len(b):
            continue
        _, j = P_tree(a).query(X[b], k=min(24, len(a)), workers=-1)
        N = P.lab[a][j]
        m = np.median(N, 1)
        spread = np.median(np.linalg.norm(N - m[:, None], axis=2), 1)
        odd = np.clip(np.linalg.norm(L[b] - m, axis=1) / np.maximum(2.5 * spread, 6) - 1, 0, 1)
        wild = np.clip(sheen[b] / (2.5 * np.median(sheen[a][j], 1) + 1e-6) - 1, 0, 1)
        w = np.maximum(_ramp(light[b], 0.05, 0.02), _ramp(light[b], 0.5, 0.25) * np.maximum(odd, wild))
        count["unseen or odd"] = count.get("unseen or odd", 0) + int((w > 0.05).sum())
        out = P.distance(t, L[b])
        if t == HAIR:   # light and shade vary from strand to strand, the tint does not
            tint = cKDTree(P.lab[a][:, 1:]).query(L[b][:, 1:], k=[max(3, int(0.02 * len(a)))], workers=-1)[0][:, 0]
            strand = np.maximum(_ramp(out, 1, 1.5), _ramp(tint, 8, 16))
            count["strand"] = int((strand > np.maximum(w, 0.05)).sum())
            w = np.maximum(w, strand)
        put(b, w, a, blind=_ramp(light[b], 0.1, 0.03))

    for t in P.ref:   # stained
        if t == HAIR:
            continue
        i = np.nonzero((pair == t) & ~own & (W < 0.5))[0]
        out = P.distance(t, L[i])
        i, out = i[out > 1.15], out[out > 1.15]
        for o in P.ref:
            if o == t or not len(i) or (o in SKIN and t in SKIN):
                continue
            touches = P.trees[o].query(X[i], distance_upper_bound=0.025, workers=-1)[0] < np.inf
            k = i[touches]
            if not len(k):
                continue
            w = _ramp(out[touches], 1.15, 1.45) * (P.distance(o, L[k]) < 0.8)
            a = P.ref[t][P.distance(t, P.lab[P.ref[t]]) < 0.9]
            if (w > 0.05).sum() > 20 and len(a) > MIN_REFERENCES:
                put(k, w, a)
                count[f"{GOLIATH[t]} stained by {GOLIATH[o]}"] = int((w > 0.05).sum())

    top, bottom = np.percentile(X[:, 1], 99.9), np.percentile(X[:, 1], 0.1)   # a belt is apparel too, but not headwear
    cover = (tag == HAIR) | (np.isin(tag, (APPAREL, EYEGLASS)) & (X[:, 1] > top - 0.18 * (top - bottom)))
    if (tag == HAIR).sum() > 300:   # covered
        bare = np.zeros(len(X))
        bare[~cover] = seen(S.take(f, ~cover))
        clear = cKDTree(X[cover & (opacity > 0.3)]).query(X, distance_upper_bound=0.02, workers=-1)[0] == np.inf
        for t in np.unique(pair[~own & ~cover]):
            c = np.nonzero((pair == t) & ~own & (bare > 0.1) & (light < 0.6) & (bare > 1.4 * light))[0]
            a = P.references(t)
            if a is None or not len(c):
                continue
            a = a[(light[a] > WELL_SEEN) & (bare[a] < 1.2 * light[a]) & clear[a]]
            if len(a) < 100:
                continue
            w = _ramp(bare[c] / np.maximum(light[c], 0.02), 1.4, 2.0) * _ramp(light[c], 0.6, 0.4)
            put(c, w, a, 40, blind=np.ones(len(c)), last=True)
            count["covered by hair"] = count.get("covered by hair", 0) + int((w > 0.05).sum())

    for t in MOUTH:
        i = np.nonzero(tag == t)[0]
        if len(i) < 100:
            continue
        j = cKDTree(X[i]).query(X[i], k=33, workers=-1)[1][:, 1:]
        m = np.median(L[i][j], 1)
        spread = np.median(np.linalg.norm(L[i][j] - m[:, None], axis=2), 1)
        odd = np.linalg.norm(L[i] - m, axis=1) / np.maximum(2.5 * spread, 8)
        wild = sheen[i] / np.maximum(3 * np.median(sheen[i][j], 1), 0.15)
        lip = t < 26   # what shows of the lips at rest was seen
        w = _ramp(np.maximum(odd, wild), 1, 1.5) * (_ramp(light[i], 0.7, 0.5) if lip else 1)
        T[i], W[i] = np.median(rgb[i][j], 1), w
        count["mouth"] = count.get("mouth", 0) + int((w > 0.05).sum())

    out = _blend(f, T, W)
    wide = np.exp(np.max([f[f"scale_{i}"] for i in range(3)], 0)) > 0.007
    drop = (tag == HAIR) & (light < 0.12) & wide   # unseen and wide: smears once the hair swings
    log(f"recolour: {int((W > 0.05).sum())} of {len(X)} splats: {count}; {int(drop.sum())} wide unseen hair splats dropped")
    return S.take(out, ~drop)


# --- by side of the armpit ---
def behind_arms(f: dict, arm: np.ndarray, loose: np.ndarray, log=print) -> tuple[dict, np.ndarray]:
    """What comes into view only with the other side of the armpit away was never seen, or seen in the crease's shadow:
    it takes the colour of the same kind (skin or upper garment) on its own side where nothing is in the way. Splats
    beyond the reach of either side (`loose`) that nobody sees are dropped. -> fields, [N] bool kept"""
    X, tag, rgb = S.xyz(f), tags(f), S.rgb(f).astype(float)
    light, alone = seen(f), np.zeros(len(X))
    for side in (arm, ~arm):
        alone[side] = seen(S.take(f, side))
    pair = np.array([RIGHT_TO_LEFT.get(t, t) for t in tag])
    W, T, changed = np.zeros(len(X)), rgb.copy(), 0
    for side in (arm, ~arm):
        for kind in (BODY_SKIN, (APPAREL, UPPER)):
            own = side & np.isin(pair, kind)
            i = np.nonzero(own & (((alone > 1.4 * light) & (light < 0.6)) | (alone < 0.08)))[0]
            a = np.nonzero(own & (light > WELL_SEEN) & (alone < 1.15 * light))[0]
            if len(a) < MIN_REFERENCES or not len(i):
                continue
            d, j = cKDTree(X[a]).query(X[i], k=40, workers=-1)
            N = lab(rgb[a])[j]
            m = np.median(N, 1)
            spread = np.maximum(np.median(np.linalg.norm(N - m[:, None], axis=2), 1), 2.5)
            e = -((N - m[:, None]) ** 2).sum(2) / (2 * spread[:, None] ** 2) - 2 * (d / d[:, -1:]) ** 2
            e = np.exp(e - e.max(1, keepdims=True))
            T[i] = (e[..., None] * rgb[a][j]).sum(1) / e.sum(1)[:, None]
            W[i] = _ramp(light[i], 0.6, 0.4)
            changed += int((W[i] > 0.05).sum())
    keep = ~(loose & (light < 0.25))
    log(f"recolour: {changed} splats behind the arms, {int((~keep).sum())} scraps between arm and body dropped")
    return S.take(_blend(f, T, W), keep), keep
