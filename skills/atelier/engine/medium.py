"""재료별 칠하기: 목표까지 채우기(lay), 문지르기(rub), 결의 방향(comb), 모양 합치기(merge), 과슈의 또렷한 면(crisp)과 명암(planes), 수채와 먹의 물칠(wash),
눕힌 붓의 갈필(swipe), 힘이 변하는 선(swell). 모든 획은 c.stroke로 긋는다.
마스크와 지도는 캔버스 단위 크기 (h, w) 배열, 결의 방향은 라디안, 진하기는 0(바탕 그대로)~1(그 재료의 가장 진한 상태), 색은 선형 RGB다.
그림의 인상을 정하는 것(색, 결의 방향, 힘을 모을 자리, 짙은 쪽)은 늘 부르는 쪽이 정한다. 여기 있는 기본값은 재료의 성질뿐이다."""
from hand import *

__all__ = ["MEDIA", "lay", "rub", "comb", "extend", "merge", "crisp", "planes", "wash", "swipe", "swell"]

# w 겹마다의 폭(큰 붓에서 작은 붓으로) / reach 획의 길이(= reach * w ** .6) / n 한 줌에 긋는 획 수 / gap 그 간격(폭에 대한 비) / sway 손목의 흔들림(라디안)
# turn 겹마다 결에서 돌리는 각 / tol 봐주는 어긋남(밝기 0~1) / delta 목표가 이만큼 달라지는 데서 획을 끊는다 / vary 획마다의 색 차이
# thick 물감 두께(어두운 데, 밝은 데) / touch 종이 결에 닿는 몫(옅은 데, 짙은 데) / mix 그 몫의 들쭉날쭉함 / share 한 획이 모자란 양을 메우는 몫
# rub 폭이 이보다 넓은 겹은 문질러 편다(0이면 안 문지른다) / own c.stroke의 조절값
MEDIA = dict(
    oil=dict(tool="filbert", w=(46, 25, 13, 7), reach=13, n=(1, 3), gap=.75, sway=.12, turn=0., tol=.03, delta=.08, vary=.01,
             thick=(.25, 1.), rub=0, own={}),
    coal=dict(tool="chalk", w=(44, 24, 12, 6), reach=14, n=(1, 3), gap=.8, sway=.16, turn=.12, tol=.035, delta=.2, vary=0.,
              touch=(.45, 1.), mix=.35, share=.55, rub=30, own=dict(skip=.1, streak=0., jit=0., press="brush")),
    pastel=dict(tool="chalk", w=(16, 9, 5), reach=11, n=(3, 7), gap=.95, sway=.12, turn=.15, tol=.045, delta=.12, vary=.01,
                touch=(.4, .8), mix=.3, share=.9, rub=0, own=dict(skip=.2, streak=.1, jit=.03, press="flat")),
    pencil=dict(tool="pencil", w=(7, 2.6, 1.2), reach=26, n=(6, 13), gap=.85, sway=.06, turn=.22, tol=.035, delta=.25, vary=0.,
                touch=(.85, 1.), mix=.15, share=.45, rub=0, own=dict(skip=.04, press="flick")),
    dry=dict(tool="gouache", w=(10, 6), reach=12, n=(1, 2), gap=1., sway=.1, turn=.1, tol=.06, delta=.15, vary=.01,
             touch=(.6, 1.), mix=.2, share=1., rub=0, own=dict(skip=.5, dens=3.4, press="brush")),
    eraser=dict(tool="eraser", w=(12, 6), reach=10, n=(1, 3), gap=.9, sway=.15, turn=.1, tol=.05, delta=.2, vary=0.,
                touch=(.7, 1.), mix=.2, share=.8, rub=0, own=dict(skip=.1, press="taper")))

_lab = lambda a: cv2.cvtColor(np.ascontiguousarray(a, np.float32), cv2.COLOR_LRGB2Lab) / 100          # 눈에 고른 간격(밝기 0~1)
_rgb = lambda a: np.clip(cv2.cvtColor(np.ascontiguousarray(a, np.float32) * 100, cv2.COLOR_Lab2LRGB), .001, 1)
_side = lambda v: np.c_[-v[:, 1], v[:, 0]]                               # 나아가는 방향의 옆


def _dist(m):
    """가장자리까지의 거리. 면 안은 +, 밖은 -"""
    a = np.asarray(m, np.uint8)
    return np.clip(cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5), -1e4, 1e4) + .5 - a


def _pick(a, p):
    """배열 a에서 점들의 값. 밖은 가장자리 값"""
    return a[np.clip(p[..., 1].astype(int), 0, a.shape[0] - 1), np.clip(p[..., 0].astype(int), 0, a.shape[1] - 1)]


def _even(a, m, s):
    """눈을 가늘게 뜨고 본 색: 면 m 안의 색끼리만 고르게 편다"""
    k = (2 * int(s) + 1,) * 2
    return cv2.blur(a * m[..., None], k) / np.maximum(cv2.blur(m, k), .01)[..., None]


def _grip(c, touch, skip):
    """종이 결의 touch(0~1)만큼에 닿게 누르는 힘(cover). 종이가 달라도 같은 몫에 묻는다"""
    return (1 - np.quantile(c.T[::5, ::5], 1 - np.clip(touch, 0, 1))) / .8 + .5 * skip


def _flow(amount, tool, w, k):
    """닿은 자리를 amount(0~1)만큼 덮는 flow. 한 화소를 지나는 털의 수로 셈한다"""
    px = np.maximum(w * k, 1.5)
    return np.clip(-np.log(1 - np.clip(amount, 0, .95)) * tool["dens"] * (px + 2) / px / (3 + 4.8 * tool["depth"]), .008, .9)


def _amount(c, col, t):
    """바탕에 이 색을 얼마나 섞으면 진하기 t가 되나. 진하기는 눈에 고른 간격이라 섞는 양과는 다르다"""
    p = np.cbrt(np.mean(col) / max(np.mean(c.ground), .001)) + 1e-6
    return np.clip((1 - (1 + (p - 1) * np.clip(t, 0, 1)) ** 3) / (1 - p ** 3), 0, .97)


def _trace(p, L, ang, bend, ok, step):
    """시작점들에서 결을 따라 앞뒤로 L/2씩 나아간다. 막히면 걸음을 줄여 끝까지 붙인다 -> 점 (n, 2K+1, 2), 처음, 끝"""
    n, K = len(p), int(np.ceil(L.max() / 2 / step)) + 3
    X, e, row = np.repeat(p[:, None], 2 * K + 1, 1), np.zeros((2, n), int), np.arange(n)
    for s, sg in enumerate((1, -1)):
        q, d, h, far = p, None, np.full(n, float(step)), np.zeros(n)
        for _ in range(K):
            a = ang(q) + bend * sg * far / L
            v = np.c_[np.cos(a), np.sin(a)] * sg
            if d is not None:
                v *= np.where((v * d).sum(1) < 0, -1, 1)[:, None]          # 결은 축이라 앞뒤가 없다. 가던 쪽으로 간다
            z = q + v * h[:, None]
            go = (h > step / 8) & (far + h <= L / 2) & ok(z, v)
            e[s] += go
            far, h, d, q = far + h * go, np.where(go, h, h / 2), v, np.where(go[:, None], z, q)
            X[row[go], K + sg * e[s][go]] = q[go]
    return X, K - e[1], K + e[0] + 1


def lay(c, kind, mask, goal, grain, focus, r, col=None, **kw):
    """목표까지 채우기: 화면을 보고, 목표에 모자란 자리에만 결을 따라 획을 얹는다. 면 밖으로는 나가지 않는다(가장자리에서 한 단위쯤). 획 수를 돌려준다.
    kind: MEDIA의 재료. grain: 결의 방향(라디안 하나 또는 (h, w))
    goal: 색 지도 (h, w, 3), 또는 한 가지 색 col로 칠할 때의 진하기 지도 (h, w). 색 지도에 col로 분필(물감)들의 색을 주면 그 가운데서만 골라 쓴다
    focus: 힘을 모으는 정도 0~1(수 하나 또는 (h, w)). 0이면 손대지 않는다. 낮을수록 (가) 앞의 넓은 겹에서 멈추고 (나) 큰 어긋남만 고치고
           (다) 군데군데 비워 둔다. 1이면 끝 겹까지 다듬는다
    kw: MEDIA의 값이나 c.stroke의 조절값을 바꾼다. w(겹마다의 폭)는 면의 크기에 맞춰 정한다"""
    mask = np.asarray(mask, bool) & (np.asarray(focus) > 0)
    assert mask.shape == (int(c.h), int(c.w)), "마스크와 지도는 캔버스 단위 크기 (h, w)다"
    if not mask.any():
        return 0
    o, n0, two = {**MEDIA[kind], **kw}, c.n, lambda v: np.broadcast_to(v, 2)
    own = {**o["own"], **{k: v for k, v in kw.items() if k not in MEDIA[kind]}}
    tool, W, nn = {**TOOL[o["tool"]], **own}, np.atleast_1d(o["w"]), np.mean(o["n"])
    ry, rx, P = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0)), int(W.max()) + 3
    iy, ix = np.arange(ry[0] - P, ry[-1] + P + 1), np.arange(rx[0] - P, rx[-1] + P + 1)

    def cut(a, *ch):
        """면 둘레만 떼어 본다. 화면 끝에서는 값을 늘여 붓이 종이 밖으로 지나가게 한다"""
        a = np.broadcast_to(np.asarray(a, np.float32), mask.shape + ch)
        return np.take(np.take(a, iy, 0, mode="clip"), ix, 1, mode="clip")

    m, G, F, goal, paper = cut(mask), cut(grain), cut(focus), np.asarray(goal, np.float32), _lab(np.reshape(c.ground, (1, 1, 3)))[0]
    on = ((iy >= 0) & (iy < mask.shape[0]))[:, None] & (ix >= 0) & (ix < mask.shape[1]) & (m > 0)
    blot = cv2.resize(r.random((len(iy) // 40 + 2, len(ix) // 40 + 2)).astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_CUBIC)
    F = F * (1 + (2 * blot - 1) * (1 - F)) + 1e-6                        # 덜 그린 자리는 고르지 않게 덜 그린다
    top, D = np.ceil(F * len(W) - .01) - 1, _dist(m)                     # top: 그 자리를 지나는 마지막 겹
    ink = None if col is None else _lab(np.atleast_2d(np.asarray(col, np.float32))[None])[0]
    if goal.shape[-1:] == (3,):
        goal = cut(goal, 3)
    else:
        assert ink is not None, "진하기 지도로 칠할 때는 그 재료의 색 col을 준다"
        goal = _rgb(paper + (ink[0] - paper) * np.clip(cut(goal), 0, 1)[..., None])
    if o["tool"] == "eraser":
        ink = paper
    one = None if ink is None or len(ink) > 1 else _rgb(ink[None])[0, 0]

    def fits(z, v, wi, *lead):
        """붓의 두 모서리와 앞머리(뒷머리)가 면 안에 있는가. 가장자리는 한 단위까지 넘을 수 있다"""
        n, v = _side(v) * wi[:, None] / 2, v * wi[:, None] * tool["depth"] / 2
        return np.logical_and.reduce([_pick(D, x) > -.6 for x in (z + n, z - n, *(z + v * a for a in lead))])

    for k, w in enumerate(map(float, W)):
        L, gap = o["reach"] * w ** .6, o["gap"] * (w + 1)
        g, want = .8 * math.sqrt(L * gap * nn), goal                      # g: 한 줌이 맡는 자리의 크기
        if one is not None:                                               # 한 가지 색은 되돌릴 수 없다. 넓은 붓은 그 폭 안에서 가장 덜 칠할 데에 맞춘다
            keep = cv2.dilate if ink[0, 0] < paper[0, 0] else cv2.erode
            want = keep(np.where(m[..., None] > 0, goal, one), np.ones((2 * int(.25 * w) + 1,) * 2, np.uint8))
        want = _even(want, m, .6 * gap + 1.5)
        wl, lim = _lab(want), o["tol"] * (W[0] / w) ** .25 / F            # 가는 붓은 큰 어긋남만 고친다
        part = np.clip(2 * D / w, .3, 1) * np.clip(2 * D / nn / gap, 1 / nn, 1)       # 좁은 자리에서는 한 줌이 덮는 몫이 작다
        for look in range(3):                                             # 보고 긋기를 세 번
            now = _even(cut(glance(c), 3), m, .6 * gap + 1.5)
            e = np.sqrt(((_lab(now) - wl) ** 2).sum(-1))
            if one is not None:                                          # 한 가지 색으로는 그 색 쪽으로만 갈 수 있다
                e[((want - now) * (one - now)).sum(-1) <= 0] = 0
            cand = on & (top >= k) & (e > lim)
            new = new | cand if look else cand
            if not cand.any():
                break
            fine = max(g / 5, 1.)
            p = spots(cand, fine, r)
            p = p[r.random(len(p)) < (fine / g) ** 2 * _pick(e / part, p) / e[cand].mean()]        # 많이 어긋난 자리에 더 많이
            if not len(p):
                p = np.argwhere(cand)[r.integers(cand.sum(), size=1)][:, ::-1] + .5
            # 한 줌: 같은 손목으로 나란히 긋는 획들. 첫 획은 고른 자리에서, 나머지는 그 옆으로
            N, few = len(p), two(o["n"])
            ns = r.integers(few[0], few[1] + 1, N)
            i = np.repeat(np.arange(N), ns)
            j = np.arange(len(i)) - np.repeat(np.cumsum(ns) - ns, ns)
            big, off = np.exp(r.normal(0, .28, N)), o["turn"] * (0, 1, -1, 2, -2, 3)[k % 6] + r.normal(0, o["sway"], N)
            a = _pick(G, p) + off
            v = np.c_[np.cos(a), np.sin(a)][i]
            q = p[i] + _side(v) * (j * gap * r.choice([-1, 1], N)[i] * r.uniform(.8, 1.2, len(i)))[:, None]
            q += v * ((j > 0) * r.normal(0, .1 * L, len(i)))[:, None]
            wi = w * big[i] ** .5 * r.uniform(.8, 1.2, len(i))
            for _ in range(9):
                wi = np.where(fits(q, v, wi, 1, -1), wi, wi * .75)        # 면 안에 들 때까지 붓을 좁힌다. 많이 좁혀야 하면 다음 겹에 맡긴다
            ok = _pick(cand, q) & (q >= 0).all(1) & (q < m.shape[::-1]).all(1) & fits(q, v, wi, 1, -1)
            ok &= wi > np.where(_pick(top, q) > k, .5 * w, max(.8, .08 * w))
            if not ok.any():
                continue
            q, v, i, wi = q[ok], v[ok], i[ok], wi[ok]
            n, row = len(q), np.arange(len(q))
            Li = np.clip(L * big[i] * r.uniform(.7, 1.3, n), 3, 2.5 * L) * (.35 + .65 * np.minimum(wi / w, 1))
            tilt, here, low = off[i] + r.normal(0, o["sway"] * .25, n), _pick(wl, q), _pick(lim, q) * .5
            go = lambda z, d: fits(z, d, wi, 1) & (_pick(e, z) > low) & (((_pick(wl, z) - here) ** 2).sum(1) < o["delta"] ** 2)
            X, lo, hi = _trace(q, Li, lambda z: _pick(G, z) + tilt, r.normal(0, .2, N)[i], go, float(np.clip(w * .3, 1.5, 6)))
            # 색과 힘: 획이 지나는 자리의 목표(wm)와 지금(nm)에서 정한다
            wm, nm = _pick(want, X).mean(1), _pick(now, X).mean(1)
            S = _lab(wm[None])[0]
            if "touch" in o and one is None:
                S = S + (S - _lab(nm[None])[0]) * .4                     # 바탕이 비치는 재료는 모자란 쪽으로 조금 넘겨 고른다
            if ink is not None:
                S = ink[((S[:, None] + r.normal(0, .02, (n, 1, 3)) - ink) ** 2).sum(-1).argmin(1)]
            A, B = _rgb(S + (r.normal(0, 1, (2, N, 3))[:, i] + r.normal(0, .4, (2, n, 3))) * o["vary"] * (1.5, 1, 1))
            if "touch" in o:
                t0, t1 = two(o["touch"])
                mixed = lambda b: np.clip(((wm - b) * (A - b)).sum(1) / np.maximum(((A - b) ** 2).sum(1), 1e-5), 0, 1)        # b에 이 색을 얼마나 섞어야 목표가 되나
                need = mixed(nm)
                hit = np.clip((t0 + (t1 - t0) * np.maximum(need, mixed(np.array(c.ground)))) * r.uniform(1 - o["mix"], 1 + o["mix"], n), .1, 1)
                more = dict(flow=_flow(o["share"] * need / hit, tool, wi, c.k), cover=_grip(c, hit, tool["skip"]))
            else:
                t0, t1 = two(o["thick"])
                more = dict(thick=t0 + (t1 - t0) * np.clip(S[:, 0], 0, 1))
            l0, l1 = (_pick(wl, X[row, z])[:, 0] for z in (lo, hi - 1))
            flip = np.where(np.abs(l0 - l1) > .03, l0 > l1, (r.random(N) < .5)[i])        # 짙은 쪽에서 시작해 밝은 쪽으로 힘을 뺀다
            for z in range(n):
                b = X[z, lo[z]:hi[z]]
                if len(b) > 2:
                    b = b[np.unique(np.linspace(0, len(b) - 1, min(len(b), 7)).round().astype(int))][::-1 if flip[z] else 1]
                else:
                    b = q[z] + v[z] * wi[z] * [[-.1], [0], [.1]]         # 갈 데가 없으면 찍는다
                c.stroke(o["tool"], b + (ix[0], iy[0]), wi[z], A[z], B[z], **{**{u: float(x[z]) for u, x in more.items()}, **own})
        if 0 < o["rub"] <= w:                                             # 이 겹에서 새로 칠한 자리만 문지른다
            yx = np.dstack(np.meshgrid(np.arange(mask.shape[1]), np.arange(mask.shape[0]))) - (ix[0], iy[0])
            rub(c, mask & _pick(new, yx), grain, r, w * .45)
    return c.n - n0


def rub(c, mask, grain, r, w=14, flow=.14):
    """손가락이나 찰필로 문지른다: 길이가 폭과 비슷한 mop을 결의 앞뒤로 크게 흔들며 촘촘히. 길게 그으면 쇠붙이를 솔질한 줄무늬가 된다"""
    n0, D = c.n, _dist(mask)
    p = spots(D > max(min(.4 * w, .5 * D.max()), 0), .6 * w, r)
    a = _pick(np.broadcast_to(np.asarray(grain, np.float32), D.shape), p) + r.normal(0, .6, len(p))
    wi = np.minimum(w * np.exp(r.normal(0, .35, len(p))), _pick(D, p) * 1.05)
    for q, d, k in zip(p, np.c_[np.cos(a), np.sin(a)] * wi[:, None] / 2, wi):
        c.stroke("mop", [q - d, q + r.normal(0, .1 * k, 2), q + d], k, c.ground, flow=flow, pick=.05)
    return c.n - n0


def comb(c, guides):
    """결의 방향 지도(라디안). 길잡이가 곡선(점 목록)이면 그 곡선이 뻗는 쪽, (h, w) 배열(마스크, 빛 지도)이면 그 경계를 따라 도는 쪽이다.
    길잡이 위에서는 그 방향 그대로이고 사이는 가까운 쪽부터 섞인다. 가로질러 도는 결은 결과에 math.pi / 2를 더한다"""
    h, w = int(c.h), int(c.w)
    z = np.zeros((h // 4 + 1, w // 4 + 1), np.complex64)                  # 두 배 각으로 더한다. 결은 축이라 180도 돌면 같은 것이다
    for g in guides:
        if np.shape(g) == (h, w):
            a = cv2.GaussianBlur(cv2.resize(np.asarray(g, np.float32), z.shape[::-1], interpolation=cv2.INTER_AREA), (0, 0), 1.2)
            d = -(cv2.Sobel(a, cv2.CV_32F, 1, 0) + 1j * cv2.Sobel(a, cv2.CV_32F, 0, 1)) ** 2
            z += d / (np.abs(d).max() + 1e-9)
        else:
            q = np.c_[path(g, 2.)]
            d = np.gradient(q @ [1, 1j]) ** 2
            i, j = (q[:, ::-1] / 4).astype(int).T
            ok = (q >= 0).all(1) & (i < z.shape[0]) & (j < z.shape[1])
            np.add.at(z, (i[ok], j[ok]), (d / (np.abs(d) + 1e-9))[ok])
    f = np.dstack([z.real, z.imag])
    f = sum(cv2.GaussianBlur(f, (0, 0), s) / s for s in 1.5 * 2.2 ** np.arange(7))
    f = cv2.resize(f / (np.abs(f).max(-1, keepdims=True) + 1e-20), (w, h))
    return np.arctan2(f[..., 1], f[..., 0]) / 2


def extend(a, m):
    """지도 a(밝기, 색, 결)에서 면 m 안의 값을 밖으로 이어 늘인다: 면 밖에는 가장 가까운 안쪽 화소의 값이 온다. 뒤의 면을 앞의 것 밑까지 넓혀 칠할 때 쓴다"""
    a, m = np.asarray(a), np.asarray(m, bool)
    if a.ndim < 2 or not m.any():
        return a
    near = cv2.distanceTransformWithLabels(np.uint8(~m), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]        # 화소마다 가장 가까운 안쪽 화소의 번호
    to = np.zeros(near.max() + 1, np.int64)
    to[near[m]] = np.flatnonzero(m)
    return a.reshape(-1, *a.shape[2:])[to[near]]


_ismask = lambda s: isinstance(s, np.ndarray) and s.ndim == 2 and s.shape[1] > 2
_list = lambda s: [s] if _ismask(s) or len(s) and np.ndim(s[0]) == 1 else list(s)        # 모양 하나든 목록이든 목록으로


def _rims(add, cut=(), grow=0.):
    """모양들을 합치고 cut을 뺀 뒤 grow만큼 넓힌(음수면 줄인) 매끈한 [(바깥선, 그 안의 구멍들), …]. 구멍 속의 섬은 따로 선다. 단위보다 촘촘한 판에서 다룬다"""
    box = []
    for p in _list(add):
        if _ismask(p):                                                    # 화면 끝에 닿은 면은 종이 밖까지 늘인다
            for a, n in ((np.flatnonzero(p.any(0)), p.shape[1]), (np.flatnonzero(p.any(1)), p.shape[0])):
                box.append((a[0] - 20 * (a[0] == 0), a[-1] + 1 + 20 * (a[-1] == n - 1)) if len(a) else (0, 0))
        else:
            box += list(zip(np.min(p, 0), np.max(p, 0)))
    if not box or not np.ptp(box, 1).any():
        return []
    box = np.array(box, float).reshape(-1, 2, 2)
    lo, hi = np.floor(box[..., 0].min(0)) - 3 - max(grow, 0), np.ceil(box[..., 1].max(0)) + 3 + max(grow, 0)
    k = 4 if (hi - lo).max() < 600 else 2 if (hi - lo).max() < 1600 else 1
    stair = k * (3 if any(map(_ismask, _list(add) + _list(cut))) else 1)   # 마스크는 한 단위짜리 계단이 있어 더 길게 고른다
    W, H = map(int, (hi - lo) * k)
    ms = [np.zeros((H, W), np.uint8) for _ in "ab"]
    for z, s in zip(ms, (add, cut)):
        for p in _list(s):
            if _ismask(p):
                M = np.float32([[k, 0, (.5 - lo[0]) * k - .5], [0, k, (.5 - lo[1]) * k - .5]])
                p = cv2.warpAffine(p.astype(np.float32), M, (W, H), borderMode=cv2.BORDER_REPLICATE)
                z |= (cv2.GaussianBlur(p, (0, 0), k) > .5).astype(np.uint8)
            else:
                cv2.fillPoly(z, [np.round((np.asarray(p, float) - lo) * k * 16 - 8).astype(np.int32)], 1, shift=4)
    a = ms[0] & (1 - ms[1])
    cs, tree = cv2.findContours((_dist(a) > -grow * k).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = {}
    for i in sorted(range(len(cs)), key=lambda i: (tree[0][i][3] >= 0, -len(cs[i]))):       # 바깥선이 먼저, 그 안에서는 큰 것부터
        q = cs[i][:, 0].astype(float)
        if len(q) >= 8:
            n = min(stair, len(q) // 8)
            q = np.vstack([q[-n:], q, q[:n]])
            q = np.stack([np.convolve(x, np.ones(2 * n + 1) / (2 * n + 1), "valid") for x in q.T], 1)
            q, up = (q[::k] + .5) / k + lo, tree[0][i][3]
            if up < 0:
                out[i] = q, []
            elif up in out:
                out[up][1].append(q)
    return list(out.values())


def merge(shapes, cut=(), grow=0.):
    """모양(다각형 또는 마스크)들을 합치고 cut을 뺀 매끈한 바깥선들. 큰 것부터. grow: 그만큼 넓힌다(음수면 줄인다)"""
    return [P for P, _ in _rims(shapes, cut, grow)]


def _join(P, holes):
    """구멍 뚫린 면을 다각형 하나로: 가까운 구멍부터 실금으로 잇는다. 오가며 두 번 지나간 실금은 채우면 지워진다"""
    few, new, best = lambda q: q[::len(q) // 800 + 1], P, {i: (np.inf,) for i in range(len(holes))}
    while best:
        for i in best:                                                    # 구멍마다 (거리, 이을 자리, 구멍의 몇째 점)
            a, b = few(new), few(holes[i])
            d = np.abs(a @ [[1], [1j]] - (b @ [1, 1j])[None])
            j, k = np.unravel_index(d.argmin(), d.shape)
            best[i] = min(best[i], (d[j, k], *a[j], int(k) * (len(holes[i]) // 800 + 1)))
        i = min(best, key=best.get)
        _, x, y, k = best.pop(i)
        new, j = np.roll(holes[i], -k, 0), int(np.flatnonzero((P == (x, y)).all(1))[0])
        P = np.vstack([P[:j + 1], new, new[:1], P[j:]])
    return P


def crisp(c, shape, col, r, ang, w=8., vary=.02, **kw):
    """과슈의 납작하고 또렷한 면 하나: 안쪽을 ang 방향의 붓질로 메우고, 가장자리를 가는 붓으로 한 바퀴 따라 긋는다. 칠한 자리의 마스크를 돌려준다"""
    m = np.logical_or.reduce([poly(c)] + [poly(c, P) & ~poly(c, *H) for P, H in _rims(shape)])
    if not m.any():
        return m
    D = _dist(m)
    w, kw = min(w, max(1.8 * float(D.max()), 1.2)), {**dict(run=0., streak=.12, press="flat"), **kw}
    tint = lambda: np.clip(np.asarray(col, float) * np.exp(r.normal(0, vary) + r.normal(0, vary * .4, 3)), 0, 1)        # 붓에 묻힐 때마다 조금씩 다른 색
    d, n = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    core = D > .47 * w
    if core.any():
        p = (np.argwhere(core)[:, ::-1] + .5) @ np.c_[d, n]
        for y in np.arange(p[:, 1].min(), p[:, 1].max() + .3 * w, .4 * w):
            for q in clip([d * x + n * (y + r.normal(0, .06 * w)) for x in (p[:, 0].min(), p[:, 0].max())], core):
                k = tint()
                c.stroke("gouache", q[[0, len(q) // 2, -1]], w * r.uniform(.92, 1.08), k, k * .95, **kw)
    e, R = .52 * w if w > 5 else min(.52 * w, 2.), float(D.max())
    for i, e in [(R - e / 2, e)] * (e < R < w) + [(e / 2, e)] + [(1., 2.)] * (w > 5):        # 작은 모양은 한가운데부터. 넓은 붓이 남긴 틈을 메우고, 끝은 가는 붓으로 세운다
        rims = _rims(shape, grow=-i)
        for q in [P for P, _ in rims] + [h for _, H in rims for h in H]:
            c.stroke("gouache", np.vstack([q, q[:1]]), e, tint(), **{**kw, "press": "even", "spread": 1., "depth": .8, "cover": 2.2})
    return m


def _whole(z, m, e):
    """면 m 안의 조각들 z에서 가장 깊은 데가 e보다 얕은 섬(부스러기, 윤곽에 붙은 실)을 버린다. 깊이는 m의 윤곽이 아니라 이웃 면과의 경계에서 잰다"""
    lab, deep = cv2.connectedComponents(np.uint8(z), connectivity=4)[1], cv2.distanceTransform(np.uint8(z | ~m), cv2.DIST_L2, 5) > e
    return z & np.isin(lab, np.unique(lab[z & deep]))


def planes(c, mask, light, cols, cuts, r, ang, w=8., **kw):
    """과슈의 명암: 밝기 지도를 문턱들로 끊어, 가운데 색으로 다 덮고 그늘 쪽과 빛 쪽으로 한 면씩 crisp로 얹는다. cols와 같은 차례로 그 색을 칠한 마스크들을 돌려준다
    cols: 그늘에서 빛까지의 색들, cuts: 그 사이의 문턱들(색보다 하나 적다). 층마다 말리고 칠한다(젖은 위에 칠하면 아래 색이 끌려와 옅어진다)
    먼저 얹는 넓은 면은 뭉뚱그리고 뒤로 갈수록 지도에 가깝게 끊어 경계가 등고선처럼 나란해지지 않게 한다. 붓 폭 w보다 작은 섬과 틈은 버린다"""
    assert len(cuts) == len(cols) - 1, "문턱(cuts)은 색(cols)보다 하나 적다"
    m, k, box = np.asarray(mask, bool), len(cols) // 2, np.ones((3, 3), np.uint8)
    inn, out = cv2.erode(np.uint8(m), box), [m] * len(cols)
    light = np.float32(extend(light, (inn | m & (1 - cv2.dilate(inn, box))) > 0))        # 윤곽의 맨 바깥 화소는 믿지 않고 안쪽 값을 잇는다
    for i in (k, *range(k - 1, -1, -1), *range(k + 1, len(cols))):
        if i != k:
            b = cv2.GaussianBlur(light, (0, 0), .6 * w / abs(i - k))
            z = m & (b < cuts[i] if i < k else b >= cuts[i - 1])
            for _ in "섬", "틈":                                          # 뒤집어 가며 작은 섬을 버리고 작은 틈을 메운다
                z = m & ~_whole(z, m, .5 * w)
            out[i] = z
        c.dry()
        crisp(c, out[i], cols[i], r, ang + r.normal(0, .12) * (i != k), w, **kw)
    return out


def wash(c, shape, col, r, col2=None, load=.5, wet=0., inside=None, keep=(), shift=None, bloom=.3, **kw):
    """수채와 먹의 물칠 한 번. 획 수를 돌려준다. shape: 다각형이나 마스크, 또는 그 목록(합쳐서 칠한다). load 농도, wet 가장자리가 풀리는 폭
    inside: 이 모양 밖으로는 나가지 않는다(가장자리가 딱 떨어진다). keep: 종이로 남길 모양들. bloom: 젖은 동안 떨군 색의 양(0이면 고른 물칠)
    shift=(dx, dy): 칠을 그쪽으로 밀어 반대쪽을 그만큼 비운다. 민 쪽은 모양을 따라 또렷하고 비운 쪽은 wet만큼 풀린다(둥근 그늘, 접힌 데의 한쪽)"""
    n0, far, kw = c.n, 2 * (c.w + c.h), {**dict(pool=.12, grain=.1, edge=.3, rough=.8), **kw}

    def only(q):
        """q의 바깥을 다 덮는 열쇠 구멍 모양. resist에 넣으면 물감이 q 안에만 남는다"""
        q = np.roll(q, -int(q[:, 0].argmin()), 0)
        a = (-far, q[0, 1])
        return np.vstack([[a], q, q[:1], [a, (-far, -far), (far, -far), (far, far), (-far, far), a]])

    isles = [(None, [])] if inside is None and shift is None else _rims(shape if inside is None else inside)
    keep = [_join(*q) for q in _rims(keep)]
    for P, H in _rims(shape):
        if shift is None:
            P, H = _join(P, H), []                                        # 구멍의 가장자리도 바깥 가장자리처럼 풀린다
        else:
            v, g = np.array(shift, float), 1.3 * wet
            P = merge(P, grow=g)[0] + v / (np.hypot(*v) + 1e-9) * (max(np.hypot(*v), g) + g)
        for z, Z in isles:
            m = poly(c, P) & (True if z is None else poly(c, z))
            s, D = math.sqrt(m.sum()), _dist(m)
            if D.max() < .15 * wet + .4:                                  # 번지는 폭보다 훨씬 작은 부스러기는 건너뛴다(칠하면 얼룩만 남는다)
                continue
            o = {"load": load, "wet": wet, "resist": H + Z + keep + ([] if z is None else [only(z)]), **kw}
            w, p = float(np.clip(s / 4, 6, 60)), np.argwhere(D > .3 * D.max())
            c.stroke("area", P, w, col, col2, **o)
            for y, x in p[r.integers(len(p), size=int(np.clip(s / 28, 2, 7)) if bloom > 0 else 0)]:        # 젖은 동안 떨군 얼룩. 크기가 저마다 다르고 면 안에서 풀린다
                a, t, u = min(s * r.uniform(.12, .38), (D[y, x] + wet) / 1.3), r.uniform(0, math.pi), np.linspace(0, 2 * math.pi, 24, endpoint=False)
                e = np.c_[np.cos(u), np.sin(u) * r.uniform(.45, 1)] * a @ [[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]] + (x, y)
                c.stroke("area", e, w, col if col2 is None or r.random() < .5 else col2, **{
                    **o, "load": o["load"] * bloom * r.uniform(.3, 1.2), "wet": a * r.uniform(.3, .7), "edge": 0., "fade": (1., 1.)})
    return c.n - n0


def _axis(pts, *vals):
    """고르게 나눈 가운데 선과 옆 방향, 그리고 선을 따라간 값들(수 하나 또는 목록)"""
    C = np.c_[path(pts, 1.5)]
    if len(C) < 4:                                                        # 짧은 선은 더 촘촘히 나눈다
        C = np.c_[path(pts, max(np.hypot(*np.diff(C, axis=0).T).sum() / 8, 1e-6))]
    d, t = np.gradient(C, axis=0), np.linspace(0, 1, len(C))
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
    return (C, _side(d), *(np.interp(t, np.linspace(0, 1, np.size(v)), np.atleast_1d(v)) for v in vals))


def swipe(c, pts, half, col, r, tone, dry, lane=4., run=.7, ends=.12, mask=None, **kw):
    """옆으로 눕힌 붓 한 번(갈필). 붓을 세로 가닥으로 나누어 가닥마다 농도와 마른 정도를 다르게 한다. half: 반폭(수 하나 또는 선을 따라간 목록)
    tone 진하기, dry 종이가 드러나는 몫: 0~1, 저마다 (나아가는 쪽에서 본 왼쪽 가장자리, 오른쪽). run: 끝으로 갈수록 더 마르는 정도
    ends: 붓끝이 둥근 정도, mask: 이 안에서만"""
    C, nr, H = _axis(pts, half)
    n, N, D = max(int(round(2 * H.max() / lane)), 2), len(C) - 1, None if mask is None else _dist(mask)
    cut = np.r_[-1, -1 + 2 * (np.arange(1, n) + r.uniform(-.42, .42, n - 1)) / n, 1]
    for j in r.permutation(n):
        u, wd = (cut[j] + cut[j + 1]) / 2, max(cut[j + 1] - cut[j], .5 * lane / H.max())
        a, b = (v[0] + (v[1] - v[0]) * (u + 1) / 2 for v in (tone, dry))
        i0 = int(np.clip(ends * u * u + abs(r.normal(0, .01)), 0, .8) * N)
        i1 = max(int(np.clip(1 - ends * 1.5 * u * u - abs(r.normal(0, .03)), .1, 1) * N), i0 + 3)
        q = (C + nr * (u * H)[:, None])[i0:i1 + 1]
        wd = max(wd * H.mean() * 1.15 * r.uniform(.78, 1.22), 1.6)
        b = float(np.clip(b + r.normal(0, .06), 0, .92))
        o = {**dict(cover=3., skip=1.2 + 2.4 * b / (1 - b), streak=.4, dens=3.8, depth=2.5, press="flat", spread=.92), **kw}
        o = {"flow": float(_flow(_amount(c, col, a) * math.exp(r.normal(0, .08)), o, wd, c.k)) * .7, **o}
        for z in [q] if mask is None else clip(q, D > .4 * wd):
            far = np.hypot(*np.diff(z, axis=0).T).sum() + 1e-9
            e = 0 if mask is None else int(.9 * wd / far * len(z) + .5)   # 털이 앞뒤로 길게 벌어지므로 마스크의 끝에서는 그만큼 먼저 뗀다
            z = z[e:len(z) - e]
            if len(z) > 2:
                c.stroke("glaze", np.vstack([z[:-1:5], z[-1:]]), wd, col, run=run * min(far / (1.5 * len(q)), 1), **o)


def swell(c, pts, w, f, col, r, tool="pencil", touch=.85, amp=.003, mask=None, **kw):
    """힘이 변하는 선: 폭 w와 진하기 f(0~1)를 선을 따라간 목록으로 준다. 연필, 목탄, 파스텔의 선과 세필(먹 tool="pen", 수채 "aqua", 유화 "round"). amp 손떨림, mask: 이 안에서만
    토막을 잇지 않는다. 끝까지 이어진 가닥들을 벌리고 모아 굵기를, 진한 구간에만 가닥을 더 얹어 진하기를 만든다"""
    pts = wob(cr(pts, 6, False) if len(pts) > 2 else pts, amp, r, 1)
    if tool in WATER:
        return _wetline(c, pts, w, f, col, mask, kw)
    C, nr, W, f = _axis(pts, w, _amount(c, col, f))
    th, o = max(float(np.clip(W.min(), .2 * W.max(), .4 * W.max())), 1.5 / c.k), {**TOOL[tool], **kw}
    n = max(int(math.ceil(1.2 * W.max() / th)), 3)
    F = -np.log(1 - f) / (1 + (n * th / np.maximum(W, th) - 1) * (1 - f))              # 겹치면 더해지는 양. 가는 데서는 가닥이 포개지므로 덜어 준다
    if tool in ("pencil", "coal", "chalk"):
        kw = {"cover": float(_grip(c, touch, o["skip"])), **kw}
    step = np.r_[0, np.linspace(F.min(), F.max(), 2 + int(np.ptp(F) / .3))] if np.ptp(F) > .05 else np.r_[0, F.mean()]
    for k, (a, b) in enumerate(zip(step, step[1:])):
        for u, x in zip(np.linspace(-1, 1, n), (r.permutation(n) + .5) / n):            # 얹은 가닥은 저마다 다른 자리에서 시작하고 끝나 마디가 보이지 않는다
            q = C + nr * (u * np.maximum(W - th, 0) / 2)[:, None]
            on = np.r_[False, (F >= (a + (b - a) * x if k else 0)) & (mask is None or at(mask, *q.T)), False]
            e = np.flatnonzero(on[1:] != on[:-1])
            for i, j in zip(e[::2], e[1::2]):
                if j - i > (3 if k else 1) and b - a > .01:                            # 얹는 가닥의 부스러기만 버린다. 바탕 가닥은 짧아도 긋는다
                    c.stroke(tool, np.vstack([q[i:j - 1:4], q[j - 1:j]]), th, col, **{
                        "flow": float(_flow(1 - math.exp(a - b), o, th, c.k)), "press": "taper" if k else "even", **kw})


def _wetline(c, pts, w, f, col, mask, kw):
    """수채의 선. 젖은 한 겹이라 가닥을 포개지 않고 폭이 변하는 면 하나로 긋는다. 더 진한 구간에는 진한 만큼 넓은 면을 겹친다"""
    dark = float(np.clip(np.mean(col), .002, .98))                                      # 물감은 바탕에 곱해진다: 눈에 고른 진하기를 농도로 바꾼다
    C, _, W, f = _axis(pts, w, 3 * np.log(1 + (np.cbrt(dark) - 1) * np.clip(f, 0, 1)) / math.log(dark))
    step = np.r_[0, np.linspace(f.min(), f.max(), 2 + int(np.ptp(f) / .3))]
    for a, b in zip(step, step[1:]):
        if b - a > .01:
            h = np.maximum(W, 1 / c.k) / 2 * np.clip((f - a) / (b - a), 0, 1) * (mask is None or at(mask, *C.T))
            for q in _rims([tube(C[i:i + 2], h[i:i + 2], 1) for i in np.flatnonzero(np.minimum(h[1:], h[:-1]) > .2 / c.k)]):
                c.stroke("area", _join(*q), max(W.max(), 1.), col, **{**dict(
                    load=float(b - a), pool=.12, grain=.1, edge=0. if a else .3, rough=min(.15 * W.mean(), .8), dir=math.atan2(*(C[-1] - C[0])[::-1])), **kw})
