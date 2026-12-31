"""손: 선을 긋고, 면을 채우고, 붓 갈 자리를 정하는 도우미. 마스크는 캔버스 단위 크기(h x w)의 bool 배열이다.
인물 뼈대, 기본 입체, 카메라, 채색 전 검사(figure.py), 덩어리와 빛(form.py), 재료별 칠하기(medium.py), 사람의 손(grasp.py)도 여기서 함께 불러온다."""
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


def cr(pts, n=8, closed=True):
    """점들을 지나는 매끈한 곡선(Catmull-Rom). 모양은 뼈대의 점에서 몇 cm 떨어진 점들로 직접 고른다."""
    p = np.asarray(pts, float)
    q = (np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([p[:1], p, p[-1:]]))[:, None]
    (p0, p1, p2, p3), t = (q[i:len(q) - 3 + i] for i in range(4)), np.linspace(0, 1, n, endpoint=False)
    t, t3 = t[:, None], np.array([x ** 3 for x in t])[:, None]                    # 세제곱은 하나씩 셈한다. 배열로 셈하면 끝자리가 달라지는 기계가 있다
    out = .5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
    out = out.reshape(-1, p.shape[1])
    return out if closed else np.vstack([out, p[-1:]])


def tube(pts, half, n=8):
    """가운데 선(팔, 다리, 소매)과 점마다의 반폭 -> 끝이 둥근 닫힌 윤곽"""
    C = cr(pts, n, closed=False)
    W = np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, len(half)), half)
    d = np.gradient(C, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
    nr = np.c_[-d[:, 1], d[:, 0]]
    A, B = C + nr * W[:, None], C - nr * W[:, None]
    a = np.linspace(0, np.pi, 9)[1:-1]
    end = np.array([C[-1] + (nr[-1] * math.cos(t) + d[-1] * math.sin(t)) * W[-1] for t in a])
    st = np.array([C[0] + (-nr[0] * math.cos(t) - d[0] * math.sin(t)) * W[0] for t in a])
    return np.vstack([A, end, B[::-1], st])


def blob(c, pts, n=8):
    """고른 점들을 매끈하게 이은 면의 마스크"""
    return poly(c, cr(pts, n))


def base(c, m, col, r, ang=None, w=None, tool="gouache", **kw):
    """면의 바탕색. 물감이 마르지 않고(run=0) 붓결이 줄무늬로 남지 않게(streak 낮게)."""
    kw.setdefault("run", 0)
    kw.setdefault("streak", .1)
    fill(c, m, col, r, tool, width=w, ang=ang, gap=.36, **kw)


def tone(c, m, col, r, d, k, ang=None, w=None, flow=.32, steps=3, tool="glaze", **kw):
    """d 쪽 가장자리에서 안쪽으로 옅어지는 그늘(glaze) 또는 빛(tool="gouache"). 형태를 따라 돈다."""
    for i in range(steps):
        b = band(m, d, k * (i + 1) / steps)
        if b.sum() > 6:
            fill(c, b, col, r, tool, width=w, ang=ang, gap=.45, inset=0, flow=flow * (1 - .25 * i), run=0, **kw)


def line(c, pts, w, col, r, tool="pencil", amp=.004, closed=False, press="line", **kw):
    """고른 점들을 지나는 선 하나. 바깥선은 그늘 쪽에만, 주름과 생김새는 짧게."""
    p = cr(pts, 8, closed) if len(pts) > 2 else np.asarray(pts, float)
    c.stroke(tool, wob(p, amp, r, 2) if amp else p, w, col, press=press, **kw)


def knit(c, m, col, r, ang, gap=3.2, L=4.5, w=1.4, flow=.35):
    """뜨개 결: 짧은 V자 획을 결 방향으로 흩어 놓는다"""
    d = np.array([math.cos(ang), math.sin(ang)])
    n = np.array([-d[1], d[0]])
    for p in spots(m, gap, r):
        a, b = p - d * L * .5 + n * .7, p + d * L * .5
        if at(m, *np.round(b).astype(int)):
            c.stroke("pencil", [a, (a + b) / 2 - n * .5, b], w, col, flow=flow * r.uniform(.6, 1.1))


def share(sc, item):
    """장면의 사람이나 물건이 화면 높이에서 차지하는 몫(0~1). 스케치에서 주인공이 너무 작은지 볼 때 쓴다."""
    o = sc.outline(item)
    P = np.vstack([np.asarray(p, float) for p in o]) if isinstance(o, list) else np.asarray(o, float)
    P = P[np.isfinite(P).all(1)]
    return float(np.ptp(np.clip(P[:, 1], 0, sc.h)) / sc.h) if len(P) else 0.


def sheet(cs, path="work/sketches.jpg", width=1000, gap=28):
    """구도 스케치 여러 장을 번호(1, 2, 3 …)를 붙여 위에서 아래로 한 장에 모은다. 폰 화면 너비에서도 한 장이 화면 가득 보인다.
    캔버스에 획을 더하지 않으므로 붓질 기록과 영상에 영향이 없다."""
    ims = []
    for c in cs:
        c.flush()
        im = c.look()
        ims.append(cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA))
    head = 70
    out = np.full((sum(im.shape[0] + head for im in ims) + gap, width + 2 * gap, 3), 255, np.uint8)
    y = 0
    for i, im in enumerate(ims):
        cv2.putText(out, str(i + 1), (gap, y + head - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 40, 40), 4, cv2.LINE_AA)
        out[y + head:y + head + im.shape[0], gap:gap + width] = im
        y += head + im.shape[0]
    p = HERE / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return p


from form import *                                      # 덩어리와 빛
from medium import *                                    # 재료별 칠하기. 이 파일의 도우미를 쓰므로 맨 끝에서 불러온다
from grasp import *                                     # 사람의 손. 위의 것을 모두 쓴다
