"""손: 선을 긋고, 면을 채우고, 붓 갈 자리를 정하는 도우미. 마스크는 캔버스 단위 크기(h x w)의 bool 배열이다.
인물 뼈대, 기본 입체, 카메라, 채색 전 검사(figure.py)도 여기서 함께 불러온다."""
from atelier import *
from figure import *


def poly(c, *shapes):
    """다각형들 -> 마스크"""
    m = np.zeros((int(c.h), int(c.w)), np.uint8)
    for p in shapes:
        cv2.fillPoly(m, [np.round(np.array(p)).astype(np.int32)], 1)
    return m.astype(bool)


def at(m, x, y):
    """배열 m에서 (x, y) 자리의 값. 화면 밖은 0"""
    x, y = np.asarray(x), np.asarray(y)
    h, w = m.shape[:2]
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    return np.where(ok, m[np.clip(y, 0, h - 1).astype(int), np.clip(x, 0, w - 1).astype(int)], m.dtype.type(0))


def wob(pts, amp, r, n=3):
    """손떨림: 중점을 조금씩 흔든다. amp=0이면 곧은 선 그대로"""
    p = np.array(pts, float)
    for _ in range(n):
        L = np.hypot(*(p[1:] - p[:-1]).T)[:, None]
        q = np.empty((2 * len(p) - 1, 2))
        q[0::2], q[1::2] = p, (p[1:] + p[:-1]) / 2 + r.normal(0, 1, (len(p) - 1, 2)) * L * amp
        p = q
    return p


def spots(mask, gap, r, cell=110):
    """면 안을 고르게 채우는 점. 한 구역씩 지그재그로 옮겨 간다."""
    h, w = mask.shape
    y, x = np.mgrid[0:h:gap, 0:w:gap].astype(float)
    x, y = (x + r.uniform(-.6, .6, x.shape) * gap).ravel(), (y + r.uniform(-.6, .6, y.shape) * gap).ravel()
    k = at(mask, x, y).astype(bool)
    x, y = x[k], y[k]
    row = (y // cell).astype(int)
    col = np.where(row % 2 == 0, x // cell, -(x // cell))
    return np.c_[x, y][np.lexsort((r.random(len(x)), col, row))]


def hatch(c, mask, ang, gap, width, r, color, tool="pencil", **kw):
    """빗금으로 면을 채운다."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return
    cx, cy, R = xs.mean(), ys.mean(), np.hypot(np.ptp(xs), np.ptp(ys)) / 2 + 5
    d, n = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    for s in np.arange(-R, R, gap):
        p = np.array([cx, cy]) + n * (s + r.normal(0, gap * .25)) + d * np.arange(-R, R, 2.)[:, None]
        k = np.r_[False, at(mask, *p.T).astype(bool), False]
        e = np.flatnonzero(k[1:] != k[:-1])
        for a, b in zip(e[::2], e[1::2]):
            if b - a > 3:
                c.stroke(tool, p[a:b][[0, (b - a) // 2, -1]] + r.normal(0, .8, (3, 2)), width * r.uniform(.8, 1.25), color, **kw)


def glance(c):
    """지금 화면의 색(선형 RGB)을 단위 크기 배열로 본다. seen[y, x]"""
    c.flush()
    return cv2.resize(c.C, (int(c.w), int(c.h)), interpolation=cv2.INTER_AREA)


def ang_of(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 6:
        return 0.
    w, v = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
    return math.atan2(v[1, 1], v[0, 1])


def band(mask, d, k):
    """덩어리의 d 쪽 가장자리를 따라 폭 k인 띠(형태를 따라 도는 그늘, 빛)"""
    dx, dy = int(round(-d[0] * k)), int(round(-d[1] * k))
    sh = np.roll(np.roll(mask, dy, 0), dx, 1)
    return mask & ~sh


def fill(c, mask, col, r, tool="gouache", width=None, ang=None, inset=.3, gap=.42, **kw):
    """빈틈 없이 채운다: 가장자리 안쪽에서 붓길을 잡아 밖으로 번지지 않게 하고, 바탕이 비치지 않게 촘촘히."""
    n = int(mask.sum())
    if n < 4:
        return
    kw.setdefault("run", .05)                           # 긴 붓길 끝에서 물감이 마르지 않게
    width = width or float(np.clip(math.sqrt(n) * .16, 1.6, 12))
    m = mask
    e = int(width * inset)
    if e >= 1:
        m2 = cv2.erode(mask.astype(np.uint8), np.ones((2 * e + 1, 2 * e + 1), np.uint8)).astype(bool)
        if m2.sum() > n * .25:
            m = m2
    hatch(c, m, ang_of(mask) if ang is None else ang, width * gap, width, r, col, tool, **kw)


def paint_person(c, sc, nm, pal, r, lab=None, names=None, light=(.5, -.87), warm="#ffe2b0", cool="#b9b0d8", ink=None):
    """사람 하나를 부위별로 칠한다. pal: coat pants boots skin hair scarf glove hat(색 '#rrggbb'). 가려진 자리는 칠하지 않는다.
    붓결은 뼈 방향, 그늘과 빛은 이어진 덩어리(얼굴, 머리카락, 몸판, 팔, 다리, 손) 전체의 가장자리를 따라 넣고,
    얼굴 선(feature)과 옷 선(fold), 한 덩어리 바깥선으로 마무리한다."""
    S = srgb
    if lab is None:
        lab, names = sc.zmap(1)
    f = sc[nm]
    xy = lambda k: np.array(sc.xy(f, k))
    BONE = dict(thigh=("hip", "knee"), shin=("knee", "ankle"), upper_arm=("shoulder", "elbow"), sleeve_up=("shoulder", "elbow"),
                forearm=("elbow", "wrist"), sleeve_lo=("elbow", "wrist"), foot=("heel", "toe"), hand=("wrist", "fingertip"), mitten=("wrist", "fingertip"))
    gl = (f.cloth or {}).get("gloves")
    groups, order = {}, [(i, pn) for i, (n, pn) in enumerate(names) if n == nm]
    for i, pn in order:
        m = lab == i + 1
        sd = pn[:2] if pn[:2] in ("l_", "r_") else ""
        kind = pn[2:] if sd else pn
        if kind.startswith("finger") or kind in ("hand", "mitten"):
            col, g = (pal["glove"] if gl else pal["skin"]), sd + "hand"
        elif kind.startswith("scarf"):
            col, g = pal["scarf"], "scarf"
        elif kind.startswith("hat"):
            col, g = pal["hat"], "hat"
        elif kind.startswith("hair"):
            col, g = pal["hair"], "hair"
        elif kind in ("head", "jaw", "nose", "ear", "neck"):
            col, g = pal["skin"], "face"
        elif kind in ("coat", "skirt", "chest", "belly", "pelvis", "delt"):
            col, g = pal["coat"], "torso"
        elif kind in ("sleeve_up", "sleeve_lo", "upper_arm", "forearm"):
            col, g = pal["coat"], sd + "arm"
        elif kind in ("thigh", "shin"):
            col, g = pal["pants"], sd + "leg"
        else:
            col, g = pal["boots"], pn
        ang = None
        k2 = kind.rstrip("0123456789")
        if k2 in BONE:
            a, b = BONE[k2]
            d = xy(f"{sd}{b}") - xy(f"{sd}{a}")
            ang = math.atan2(d[1], d[0])
        gm, _, ga = groups.get(g, (np.zeros_like(m), col, ang))
        groups[g] = (gm | m, col, ga if ga is not None else ang)
    for g, (m, col, ang) in groups.items():            # 덩어리마다 바탕 한 번(이음매 없이), 그늘(덧칠), 빛
        if not m.any():
            continue
        col = S(col)
        if g in ("torso", "scarf", "hat") or g.endswith("arm") or g.endswith("leg"):
            a0 = math.pi / 2 if g in ("torso",) else ang
            fill(c, m, col, r, ang=a0, streak=.15)
        elif g == "hair":
            fill(c, m, col, r, ang=math.pi / 2 + .25, width=max(1.4, math.sqrt(m.sum()) * .08))
        else:
            fill(c, m, col, r, ang=ang, width=max(1.2, math.sqrt(m.sum()) * .12), inset=.15)
        k = max(1.5, (.16 if g == "torso" else .28) * math.sqrt(m.sum()))
        sw = max(1.6, k * .5)
        fill(c, band(m, (-light[0], -light[1]), k), S(cool), r, "glaze", width=sw, ang=ang, inset=.25, gap=.7, flow=.28, streak=0)
        fill(c, band(m, (-light[0], -light[1]), k * .4), S(cool), r, "glaze", width=sw * .7, ang=ang, inset=.25, gap=.8, flow=.22, streak=0)
        fill(c, band(m, light, k * .4), blend(col, S(warm), .3), r, width=sw * .7, ang=ang, inset=.35, flow=.4, streak=0)
    if "hair" in groups:                                # 머리결: 정수리에서 흘러내리는 가는 선
        hm = groups["hair"][0]
        ys, xs = np.nonzero(hm)
        if len(xs) > 20:
            top = xy("crown")
            hc = S(pal["hair"])
            for _ in range(int(min(30, len(xs) / 25))):
                j = r.integers(len(xs))
                p1 = np.array([xs[j], ys[j]], float)
                d = p1 - top
                d /= np.linalg.norm(d) + 1e-6
                for q in clip([p1 - d * 4, p1 + d * 4], hm):
                    c.stroke("pencil", q, .7, blend(hc, S(warm if r.random() < .5 else "#20182a"), .3), flow=.5)
    # 얼굴 선
    fc = {"brow": blend(S(pal["hair"]), S("#000000"), .2), "eye": S("#2b2222"), "nose": blend(S(pal["skin"]), S("#5a2e22"), .45),
          "nostrils": blend(S(pal["skin"]), S("#5a2e22"), .55), "lips": S("#bf5f5b"), "lip_lo": blend(S(pal["skin"]), S("#a2524c"), .5),
          "ear": blend(S(pal["skin"]), S("#5a2e22"), .4)}
    vis = lab > 0
    keep_face = groups.get("face", (np.zeros_like(vis),))[0]
    for L in sc.lines(kinds=("feature",), names=[nm]):
        key = next((k for k in fc if k in L["part"]), None)
        if key is None:
            continue
        for q in clip(L["pts"], keep_face, step=.4):
            if len(q) > 1:
                w = .75 if key in ("eye",) else .6
                c.stroke("pen" if key in ("eye", "brow") else "pencil", q, w if key != "brow" else .9, fc[key], flow=.9 if key == "eye" else .6)
    if f.eyes == "open":
        for s_ in "lr":
            p = xy(f"{s_}_pupil")
            ix, iy = int(round(p[0])), int(round(p[1]))
            if 0 <= iy < keep_face.shape[0] and 0 <= ix < keep_face.shape[1] and keep_face[iy, ix]:
                c.stroke("pen", [p - [.2, 0], p + [.2, 0]], 1.3, S("#241c1c"))
    cc, R, semi = f._head()
    for s_ in "lr":                                     # 볼의 홍조
        P = f.points()[f"{s_}_cheek"]
        if sc.cam.facing(P, P - cc):
            q = xy(f"{s_}_cheek")
            c.stroke("glaze", [q - [1, 0], q + [1, 0]], sc.size(f, f"{s_}_cheek", 2.6), S("#f1a59b"), flow=.4)
    # 옷 선
    inkc = blend(S(pal["coat"]), S("#231c33"), .55) if ink is None else S(ink)
    torso = groups.get("torso", (np.zeros_like(vis),))[0]
    for g in groups:
        if g.endswith("arm"):
            torso = torso | groups[g][0]
    for L in sc.lines(kinds=("fold",), names=[nm]):
        if L["part"].startswith("button"):
            p = L["pts"].mean(0)
            ix, iy = int(round(p[0])), int(round(p[1]))
            if 0 <= iy < torso.shape[0] and 0 <= ix < torso.shape[1] and torso[iy, ix]:
                c.stroke("pen", [p - [.3, 0], p + [.3, 0]], max(1.2, sc.size(f, "chest", 1.4)), blend(inkc, S("#000000"), .2))
            continue
        for q in clip(L["pts"], torso, step=.5):
            if len(q) > 1:
                c.stroke("pen", q, .7, blend(inkc, S(pal["coat"]), .35), flow=.3)
    for q in sc.contour(nm, visible=True, res=2.5):     # 한 덩어리 바깥선
        c.stroke("pencil", q[np.linspace(0, len(q) - 1, min(len(q), 90)).round().astype(int)], 1.0, inkc, flow=.55)
    for part in ("hair", "scarf", "hat"):
        if part in groups:
            ps = [pn for i, pn in order if pn.startswith(part)]
            for q in sc.contour(nm, parts=ps, visible=True, res=2.5)[:2]:
                c.stroke("pencil", q[np.linspace(0, len(q) - 1, min(len(q), 50)).round().astype(int)], .7, blend(S(pal[part]), S("#231c33"), .5), flow=.4)
    return groups
