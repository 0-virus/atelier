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
