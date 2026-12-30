"""화구 상자: 바탕, 물감, 도구.

모든 획은 log에 남는다. 같은 바탕에 같은 log를 다시 칠하면 비트 단위로 같은 화면이 나온다(film.py가 이 성질로 과정을 찍는다).
좌표는 plan.json의 canvases에 적은 w x h 단위이고, 실제 픽셀은 그 scale배다.
작업 폴더는 현재 폴더이며, 저장본은 그 아래 work/에 쌓인다.
"""
import json, math, os, pickle, sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8")            # 한국어 Windows가 아니어도 한글을 출력한다
CACHE = Path.home() / ("AppData/Local" if os.name == "nt" else ".cache") / "atelier/numba"
try:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{os.getpid()}.tmp").touch()
    (CACHE / f"{os.getpid()}.tmp").unlink()
except OSError:                                 # 샌드박스: 작업 폴더에만 쓸 수 있다
    CACHE = Path.cwd() / "work/numba"
os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE))
import cv2, numba as nb, numpy as np

HERE = Path.cwd()
cv2.setNumThreads(4)
POOL = ThreadPoolExecutor(8)

# ───────────────────────── 물감: 쿠벨카-뭉크 혼색 ─────────────────────────
PIG = dict(  # 원색을 두껍게 발랐을 때의 선형 RGB 반사율
    white=(.955, .950, .935), lemon=(.90, .76, .05), yellow=(.89, .56, .025), ochre=(.50, .285, .070),
    orange=(.84, .235, .020), red=(.60, .055, .030), crimson=(.14, .008, .022), sienna=(.25, .075, .025),
    umber=(.045, .026, .015), ultra=(.012, .014, .170), cobalt=(.025, .095, .420), cerulean=(.040, .240, .450),
    viridian=(.006, .095, .062), sap=(.045, .085, .010), black=(.007, .007, .008))
_KS = {k: (1 - np.array(v)) ** 2 / (2 * np.array(v)) for k, v in PIG.items()}


def mix(**w):
    """물감 비율로 섞는다. mix(white=5, cobalt=1, sienna=.2) -> 선형 RGB"""
    t = sum(w.values())
    ks = sum(_KS[k] * v for k, v in w.items()) / t
    return np.clip(1 + ks - np.sqrt(ks * ks + 2 * ks), 0, 1).astype(np.float32)


def blend(a, b, t):
    """이미 갠 두 물감을 다시 섞는다(감산에 가까운 기하평균)."""
    a, b = np.maximum(a, 1e-3), np.maximum(b, 1e-3)
    return np.exp(np.log(a) * (1 - t) + np.log(b) * t).astype(np.float32)


def ramp(cols, v):
    """어두운 색부터 밝은 색까지 미리 개어 둔 색띠에서 v(0~1)에 맞는 색을 고른다."""
    x = min(max(float(v), 0), 1) * (len(cols) - 1)
    i = min(int(x), len(cols) - 2)
    return blend(cols[i], cols[i + 1], x - i)


def srgb(h):
    """'#rrggbb' -> 선형 RGB"""
    v = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).astype(np.float32)


_names = [k for k in PIG if k != "white"]
_tri = np.array(list(combinations(range(len(_names)), 3)))
_A = np.stack([_KS[k] for k in _names]) - _KS["white"]
_INV = np.linalg.inv(_A[_tri].transpose(0, 2, 1))


def match(hexcol):
    """목표색 -> 물감 비율. K/S가 비율에 선형이므로 3x3 연립방정식을 모든 조합에 대해 풀고 가장 가까운 것을 고른다."""
    R = np.clip(srgb(hexcol), 1e-3, .93)
    w = np.maximum(np.einsum("nij,j->ni", _INV, (1 - R) ** 2 / (2 * R) - _KS["white"]), 0)
    w /= np.maximum(w.sum(1, keepdims=True), 1)
    ks = np.einsum("ni,nij->nj", w, _A[_tri]) + _KS["white"]
    err = np.abs(np.sqrt(1 + ks - np.sqrt(ks * ks + 2 * ks)) - np.sqrt(R)).sum(1) + .004 * w.max(1)
    i = int(err.argmin())
    out = {_names[t]: round(float(v), 4) for t, v in zip(_tri[i], w[i]) if v > 1e-4}
    if w[i].sum() < 1:
        out["white"] = round(1 - float(w[i].sum()), 4)
    return out


def paints(hexes):
    """'#.. #.. #..' -> 실제 물감으로 갠 색띠(ramp에 넣는다). 어두운 색부터 적는다."""
    return [mix(**match(h)) for h in hexes.split()]


# ───────────────────────── 붓 (numba) ─────────────────────────
@nb.njit(cache=True, nogil=True)
def _drag(C, H, M, I, sid, T, N, X, Y, DX, DY, P, i0, i1, off, lon, bc, bl, bh, lift,
          hw, spread, flow, pick, thick, cover, skip, use, mode, su, r0, r1):
    hh, ww = H.shape
    n = off.shape[0]
    for i in range(i0, i1):
        p = P[i]
        if p <= 0.01:
            continue
        cx, cy, tx, ty = X[i], Y[i], DX[i], DY[i]
        w = hw * (spread + (1 - spread) * p)
        for b in range(n):
            load = bl[b]
            if load <= 0.01 or p < lift[b]:
                continue
            o = off[b]
            wob = (N[(int(i * 0.35) + b * 37) & 1023, (b * 101 + r1) & 1023] - 0.5) * 1.1
            lat, lo = o * w + wob, lon[b] * w
            x, y = cx - ty * lat + tx * lo, cy + tx * lat + ty * lo
            ix, iy = int(math.floor(x + .5)), int(math.floor(y + .5))
            if ix < 1 or iy < 1 or ix >= ww - 1 or iy >= hh - 1:
                continue
            q = cover * (0.4 + 0.6 * p) * (0.35 + 0.65 * load)
            if skip > 0:
                q -= skip * N[(int(i * su) + r0) & 1023, (int(lat * 0.9 + 4096) + r1) & 1023]
            if q <= 0:
                continue
            for yy in range(iy - 1, iy + 2):
                for xx in range(ix - 1, ix + 2):
                    k = 1 - math.sqrt((xx - x) ** 2 + (yy - y) ** 2) / 1.75
                    if k <= 0:
                        continue
                    c = (T[yy, xx] - 1 + q) * 6 + 0.5
                    if c <= 0:
                        continue
                    if c < 1:
                        k *= c
                    m = M[yy, xx]
                    if I[yy, xx] != sid:                # 이 붓질이 처음 닿는 자리에서만 젖은 물감이 묻어난다
                        I[yy, xx] = sid
                        g = pick * m * k
                        for ch in range(3):
                            bc[b, ch] += (C[yy, xx, ch] - bc[b, ch]) * g
                    a = flow * k
                    if mode == 1:                       # 글레이즈: 투명한 색유리
                        for ch in range(3):
                            C[yy, xx, ch] *= 1 - a * (1 - bc[b, ch])
                        continue
                    for ch in range(3):
                        C[yy, xx, ch] += (bc[b, ch] - C[yy, xx, ch]) * a
                    if mode == 0:                       # 물감
                        H[yy, xx] += a * (bh[b] * thick * (0.3 + 0.7 * load) - (0.12 + 0.6 * m) * H[yy, xx])
                        M[yy, xx] += a * (1 - m)
                    elif mode == 2:                     # 헝겊으로 닦아 내기
                        H[yy, xx] *= 1 - a
                        M[yy, xx] *= 1 - a
            bl[b] = load - use


@nb.njit(cache=True, nogil=True, parallel=True)
def _light(C, H, T, M, tooth, relief, gloss, lut, out):
    """캔버스를 화실 조명(오른쪽 위) 아래에서 본 모습. out은 BGR uint8."""
    hh, ww = H.shape
    lx, ly, lz = 0.48, -0.56, 0.675
    hx, hy, hz = lx, ly, lz + 1
    hn = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx, hy, hz = hx / hn, hy / hn, hz / hn
    for y in nb.prange(hh):
        y0, y1 = max(y - 1, 0), min(y + 1, hh - 1)
        for x in range(ww):
            x0, x1 = max(x - 1, 0), min(x + 1, ww - 1)
            f = tooth * math.exp(-1.6 * H[y, x])
            gx = (H[y, x1] - H[y, x0]) * relief * .5 + (T[y, x1] - T[y, x0]) * f * .5
            gy = (H[y1, x] - H[y0, x]) * relief * .5 + (T[y1, x] - T[y0, x]) * f * .5
            inv = 1 / math.sqrt(gx * gx + gy * gy + 1)
            d = (-gx * lx - gy * ly + lz) * inv / lz
            d = 0.42 + 0.58 * min(max(d, 0.1), 1.65)
            s = (-gx * hx - gy * hy + hz) * inv
            s = gloss * max(s, 0) ** 60
            for ch in range(3):
                v = C[y, x, ch] * d + s
                out[y, x, 2 - ch] = lut[min(max(int(v * 4095 + .5), 0), 4095)]


_v = np.arange(4096) / 4095
LUT = np.round(np.where(_v <= .0031308, _v * 12.92, 1.055 * _v ** (1 / 2.4) - .055) * 255).astype(np.uint8)


def _uniform(a):
    """값의 분포를 0~1로 고르게 편다. 그래야 cover=0.5가 정말 절반만 묻는다."""
    h, e = np.histogram(a, 2048)
    return np.interp(a, e[1:], np.cumsum(h) / a.size).astype(np.float32)


def _noise(n, scales, seed):
    r, out = np.random.default_rng(seed), 0
    for s, w in scales:
        a = cv2.GaussianBlur(np.tile(r.standard_normal((n, n)).astype(np.float32), (3, 3)), (0, 0), s)[n:2 * n, n:2 * n]
        out = out + w * a / a.std()
    return _uniform(out)


NOISE = _noise(1024, [(1.2, .6), (4, 1), (14, .8)], 11)
CLOUD = _noise(1024, [(10, .35), (22, 1), (48, .8)], 12)         # 물얼룩용: 잔무늬가 없다


def _linen(h, w, period, seed):
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    wav = lambda s, a: cv2.resize(r.standard_normal((h // s + 2, w // s + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * a
    u, v = (x + wav(60, 1.6)) / period, (y + wav(60, 1.6)) / period
    c = np.sin(np.pi * u) * np.sin(np.pi * v)                       # 씨실·날실이 번갈아 위로 온다
    warp = np.abs(np.sin(np.pi * u)) ** .7 * (.55 + .45 * np.sign(np.sin(np.pi * u / 1) * np.sin(np.pi * (v + .5))))
    weft = np.abs(np.sin(np.pi * v)) ** .7 * (.55 - .45 * np.sign(np.sin(np.pi * u / 1) * np.sin(np.pi * (v + .5))))
    return _uniform(np.maximum(warp, weft) + .10 * c + wav(1, .22) + wav(3, .14) + wav(10, .22))


def _paper(h, w, seed, scales):
    r = np.random.default_rng(seed)
    return _uniform(sum(a * s * cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), s) for s, a in scales))


SURFACE = dict(  # 바탕의 결. 값이 클수록 튀어나온 자리(물감이 먼저 묻는다)
    linen=lambda h, w, s: _linen(h, w, 4.4, s),                                  # 짠 천
    paper=lambda h, w, s: _paper(h, w, s, [(.8, 1), (1.8, 1.2)]),                # 보통 종이
    rough=lambda h, w, s: _paper(h, w, s, [(1., .5), (3.2, 1), (7., .7)]),       # 결이 굵은 수채지
    smooth=lambda h, w, s: .72 + .28 * _paper(h, w, s, [(.8, 1)]))               # 매끈한 종이, 판


def store(f, a):
    """다 쓴 뒤에 이름을 바꾼다. 여러 프로세스가 동시에 만들어도 반쯤 쓴 파일을 읽지 않는다."""
    t = f.with_name(f"{f.stem}.{os.getpid()}.npy")
    np.save(t, a)
    os.replace(t, f)


def path(pts, step=1.0):
    """점들을 지나는 부드러운 곡선(캐트멀-롬)을 일정 간격으로 나눈다. 단위: px"""
    p = np.asarray(pts, np.float64)
    if len(p) > 2:
        q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
        t = np.linspace(0, 1, 13)[:-1, None]
        a, b, c, d = q[:-3, None], q[1:-2, None], q[2:-1, None], q[3:, None]
        s = .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
        p = np.vstack([s.reshape(-1, 2), p[-1]])
    seg = np.hypot(*np.diff(p, axis=0).T)
    L = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(L[-1] / step), 2)
    s = np.linspace(0, L[-1], n)
    return np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])


PRESS = dict(  # 붓을 대고 떼는 손의 힘: (진행률, 압력)
    brush=([0, .06, .7, 1], [.55, 1, .9, .25]), flat=([0, .03, .95, 1], [.8, 1, 1, .7]),
    taper=([0, .3, .6, 1], [.15, 1, .85, .05]), flick=([0, .08, 1], [.7, 1, .03]),
    line=([0, .1, .5, .9, 1], [.45, .9, .75, .85, .3]), dab=([0, .3, 1], [.8, 1, .75]), even=([0, 1], [1, 1]))
_u = np.linspace(0, 1, 129)
PRESS = {k: np.convolve(np.pad(np.interp(_u, *v), 5, "edge"), np.ones(11) / 11, "valid") for k, v in PRESS.items()}

# 도구별 기본값. depth: 붓 자국의 앞뒤 두께, dens: 붓털 간격(px)
TOOL = dict(
    flat=dict(depth=.12, spread=.80, dens=1.25, press="brush", flow=.68, pick=0.01, thick=1.0, cover=1.7, skip=0., run=.55, streak=.5, jit=.05),
    filbert=dict(depth=.42, spread=.55, dens=1.5, press="brush", flow=.62, pick=0.012, thick=1.0, cover=1.7, skip=0., run=.5, streak=.45, jit=.05),
    round=dict(depth=.9, spread=.25, dens=1.6, press="taper", flow=.6, pick=0.008, thick=.8, cover=1.8, skip=0., run=.4, streak=.35, jit=.04),
    dry=dict(depth=.15, spread=.85, dens=1.5, press="brush", flow=.6, pick=0.004, thick=.7, cover=.75, skip=.45, run=.8, streak=.6, jit=.06),
    knife=dict(depth=.05, spread=.95, dens=1.2, press="flat", flow=.8, pick=0.006, thick=2.2, cover=1.55, skip=.9, run=.45, streak=.35, jit=.03),
    mop=dict(depth=.5, spread=.8, dens=2.2, press="brush", flow=.22, pick=.10, thick=.05, cover=1.8, skip=0., run=0., streak=0., jit=0.),
    wash=dict(depth=.2, spread=.9, dens=1.6, press="flat", flow=.16, pick=.0, thick=.02, cover=1.6, skip=.35, run=.5, streak=.7, jit=.06),
    coal=dict(depth=.9, spread=.45, dens=1.1, press="line", flow=.42, pick=0., thick=0., cover=.92, skip=.30, run=.1, streak=0., jit=.0),
    glaze=dict(depth=.35, spread=.9, dens=1.8, press="brush", flow=.10, pick=0., thick=0., cover=1.9, skip=.1, run=.2, streak=.3, jit=0.),
    rag=dict(depth=.8, spread=.8, dens=2.0, press="brush", flow=.10, pick=0., thick=0., cover=1.3, skip=.5, run=.2, streak=0., jit=0.))
TOOL.update(
    gouache={**TOOL["flat"], "thick": .18, "streak": .2, "flow": .8, "run": .35, "jit": .03},     # 불투명하고 납작하게 마르는 물감
    pencil=dict(depth=.9, spread=.5, dens=.9, press="line", flow=.34, pick=0., thick=0., cover=1.0, skip=.14, run=.05, streak=0., jit=0.),
    pen=dict(depth=.9, spread=.55, dens=.8, press="line", flow=.9, pick=0., thick=0., cover=2.2, skip=0., run=0., streak=0., jit=0.),
    chalk=dict(depth=.45, spread=.85, dens=1.1, press="flat", flow=.5, pick=.004, thick=0., cover=.85, skip=.32, run=.15, streak=.25, jit=.04),  # 파스텔, 콩테
    eraser=dict(depth=.7, spread=.8, dens=1.2, press="flat", flow=.35, pick=0., thick=0., cover=1.7, skip=.1, run=0., streak=0., jit=0.))
# 물로 쓰는 물감(수채, 먹). 색은 흰 바탕에 load=1로 발랐을 때 보이는 색이고, 겹칠수록 어두워진다.
#  load 농도 / wet 젖은 정도: 가장자리가 번지는 폭(단위) / edge 마르며 가장자리에 몰리는 색 / rough 가장자리의 흔들림(단위)
#  grain 종이 골에 가라앉는 알갱이 / pool 얼룩진 농담 / dry 마른 붓(0~1, 종이 결이 드러남) / fade 농도의 (시작, 끝) 배율
#  grade 획을 따라 color -> color2로 변함 / marble 두 색이 얼룩덜룩 섞임 / resist 물감이 묻지 않게 막아 둔 다각형 목록 / dir 칠해 나가는 방향(라디안)
_WATER = dict(press="taper", spread=.15, load=1., wet=0., edge=.45, rough=1.2, grain=.18, pool=.22, dry=0., fade=(1., 1.), grade=0., marble=.35, resist=(), dir=math.pi / 2)
TOOL.update(aqua=dict(_WATER), area=dict(_WATER))      # aqua: 획 하나 / area: pts가 다각형. 안쪽을 width 폭의 붓으로 이어 칠한다
WATER = ("aqua", "area")
MODE = dict(glaze=1, rag=2, eraser=2, coal=3, pencil=3, pen=3, chalk=3)


def sweep(poly, width, ang):
    """면을 채우는 왕복 붓길. (X, Y, 축, 시작, 줄 수, 줄 길이) 단위: 입력과 같다"""
    p = np.asarray(poly, np.float64)
    d, n = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    u, v = p @ d, p @ n
    rows = max(int(math.ceil(np.ptp(u) / max(width, 1e-6))), 1)
    pt = [d * (u.min() + (i + .5) * np.ptp(u) / rows) + n * e for i in range(rows)
          for e in ((v.min(), v.max()) if i % 2 == 0 else (v.max(), v.min()))]
    return np.array(pt), d, n, u.min(), v.min(), max(np.ptp(u) / rows, 1e-6), max(np.ptp(v), 1e-6), rows


def _field(h, w, zoom, r):
    """부드러운 얼룩(0~1)"""
    a, b = int(h / zoom) + 3, int(w / zoom) + 3
    t = CLOUD[np.ix_((r.integers(1024) + np.arange(a)) % 1024, (r.integers(1024) + np.arange(b)) % 1024)]
    return cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR)


class Canvas:
    def __init__(s, w, h, surface, ground, scale=2.4, seed=7, tooth=.6, relief=2.8, gloss=0.):
        """surface: SURFACE의 이름, ground: 바탕색 '#rrggbb'. tooth/relief/gloss: 결, 물감 두께, 윤기가 조명에 드러나는 정도"""
        s.w, s.h, s.k, s.seed0, s.finish, tex = w, h, scale, seed, (tooth, relief, gloss), surface
        ground = srgb(ground) if isinstance(ground, str) else ground
        s.ground = tuple(map(float, ground))
        H, W = int(h * scale), int(w * scale)
        f = HERE / "work" / f"tex_{tex}_{W}x{H}_{seed}.npy"       # 같은 천은 한 번만 짠다
        if not f.exists():
            f.parent.mkdir(exist_ok=True)
            store(f, SURFACE[tex](H, W, seed).astype(np.float32))
        s.T = np.load(f)
        s.C = np.empty((H, W, 3), np.float32)
        s.C[:] = np.asarray(ground, np.float32)
        s.C *= (1 + .02 * (s.T[..., None] - .5))
        s.H, s.M, s.I = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), np.full((H, W), -1, np.int32)
        s.log, s.n, s.todo = [], 0, []
        s.top = np.zeros((H // 24 + 2, W // 24 + 2), np.int32)

    # ── 칠하기
    def stroke(s, tool, pts, width, color, color2=None, **kw):
        rec = ("s", tool, np.asarray(pts, np.float32), float(width), tuple(map(float, color)),
               None if color2 is None else tuple(map(float, color2)), kw, s.n)
        s.n += 1
        s.log.append(rec)
        s.todo.append(rec)
        if len(s.todo) >= 1500:
            s.flush()
        return s

    def flush(s):
        """밀린 붓질을 칠한다. 겹치는 붓질은 순서를 지키고, 겹치지 않는 것끼리만 동시에 칠하므로 차례로 칠한 것과 결과가 같다."""
        part, size = [], 0.
        for rec in s.todo:                              # 넓은 물칠은 메모리를 많이 쓰므로 나누어 칠한다
            part.append(rec)
            if rec[1] in WATER:
                size += np.prod(np.ptp(rec[2], axis=0) * s.k + (rec[3] + 2 * rec[6].get("wet", 0)) * s.k + 40)
            if size > 1.5e7:
                s._flush(part)
                part, size = [], 0.
        s._flush(part)
        s.todo = []

    def _flush(s, todo):
        waves, H, W = [], *s.H.shape
        s.top[:] = 0
        for a in POOL.map(s.prepare, todo):
            m = a.get("margin", a["hw"] * 1.6 + 6)
            bx = a.get("bounds") or (a["X"].min(), a["X"].max(), a["Y"].min(), a["Y"].max())
            x0, x1 = (int(np.clip(v, 0, W - 1)) // 24 for v in (bx[0] - m, bx[1] + m))
            y0, y1 = (int(np.clip(v, 0, H - 1)) // 24 for v in (bx[2] - m, bx[3] + m))
            cell = s.top[y0:y1 + 1, x0:x1 + 1]
            k = int(cell.max())
            cell[:] = k + 1
            if k == len(waves):
                waves.append([])
            waves[k].append(a)
        for w in waves:
            list(POOL.map(lambda a: s.run(a, 0, a["n"]), w))

    def prepare(s, rec):
        _, tool, pts, width, c1, c2, kw, seed = rec
        o = {**TOOL[tool], **kw}
        r = np.random.default_rng(seed * 7919 + s.seed0)
        if tool in WATER:
            return s._water(rec, o, r)
        X, Y = path(pts.astype(np.float64) * s.k)
        n = len(X)
        gx, gy = np.gradient(X), np.gradient(Y)
        g = np.hypot(gx, gy) + 1e-9
        P = np.interp(np.linspace(0, 1, n), _u, PRESS[o["press"]])
        W = max(width * s.k, 1.5)
        nb_ = int(np.clip(W / o["dens"] * (1 + 1.6 * o["depth"]), 4, 420))
        off = np.linspace(-1, 1, nb_) + r.uniform(-1, 1, nb_) / nb_
        off = np.clip(r.permutation(off), -1, 1)
        lon = r.uniform(-1, 1, nb_) * o["depth"] * np.sqrt(1 - off * off * .96)
        row1, row2 = NOISE[int(r.integers(1024))], NOISE[int(r.integers(1024))]
        at = lambda row, f: np.interp((off + 1) * W / 2 * f % 1023, np.arange(1024), row)
        st, hh = at(row1, .8 / 2.4), at(row2, 2.2 / 2.4)
        c1 = np.array(c1)
        c2 = c1 if c2 is None else np.array(c2)
        t = np.clip(.28 + (st - .5) * 2 * o["streak"], 0, 1)[:, None]
        bc = np.exp(np.log(np.maximum(c1, 1e-3)) * (1 - t) + np.log(np.maximum(c2, 1e-3)) * t)
        bc = bc * np.exp(r.standard_normal((nb_, 1)) * o["jit"] + r.standard_normal((nb_, 3)) * o["jit"] * .35)
        bh = (.35 + .9 * hh) * (1 + .55 * np.abs(off) ** 6)
        bl = np.clip(1 - .30 * np.abs(off) ** 4 - r.uniform(0, .18, nb_), .1, 1)
        f = np.float32
        return dict(n=n, X=X, Y=Y, DX=gx / g, DY=gy / g, P=P, off=off, lon=lon, bc=np.clip(bc, 0, 1).astype(f),
                    bl=bl, bh=bh.astype(f), lift=r.uniform(0, .38, nb_) ** 1.3, hw=W / 2, o=o, mode=MODE.get(tool, 0),
                    use=o["run"] / n, r0=int(r.integers(1024)), r1=int(r.integers(1024)), tool=tool, width=width, sid=seed)

    def _water(s, rec, o, r, room=1.3):
        """물칠 한 번이 바탕에 남기는 투과율과, 붓이 그 자리에 닿는 때를 미리 구한다. 화소마다 딱 한 번 곱하므로 나누어 칠해도 결과가 같다.
        ponytail: 먼저 칠한 색이 다시 녹아 섞이지는 않는다. 젖은 색끼리의 번짐은 wet과 color2로 흉내 낸다."""
        _, tool, pts, width, c1, c2, _, seed = rec
        H, W = s.H.shape
        k, wet, rough = s.k, o["wet"] * s.k, o["rough"] * s.k
        w = max(width * k, 1.5)
        p = pts.astype(np.float64) * k
        m = 3 + wet * room + rough
        if tool == "area":
            q, d, nn, u0, v0, dr, dl, rows = sweep(p, w, o["dir"])
            X, Y = path(q[:2] if len(q) == 2 else np.repeat(q, 2, 0), max(1., dl * rows / 4000))
            pad = m + 2
        else:
            X, Y = path(p)
            pad = m + w / 2 + 2
        n = len(X)
        lo = p if tool == "area" else np.c_[X, Y]
        x0, y0 = (int(np.floor(lo[:, i].min() - pad)) for i in (0, 1))
        x1, y1 = (int(np.ceil(lo[:, i].max() + pad)) for i in (0, 1))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        base = dict(n=n, X=X, Y=Y, hw=w / 2, margin=pad + 2, o=o, tool=tool, width=width, sid=seed, water=None)
        if tool == "area":                              # flush가 겹침을 볼 때는 붓길이 아니라 면 전체를 본다
            base["bounds"] = (p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max())
        if x1 - x0 < 2 or y1 - y0 < 2:
            return base
        h_, w_ = y1 - y0, x1 - x0
        mask = np.zeros((h_, w_), np.uint8)
        if tool == "area":
            cv2.fillPoly(mask, [np.round((p - (x0, y0)) * 16).astype(np.int32)], 1, shift=4)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            u = (xx * d[0] + yy * d[1] - u0) / dr
            along = np.clip(u / rows, 0, 1)             # 색과 농도의 변화는 줄마다 끊기지 않게 방향을 따라 이어진다
            u += (_field(h_, w_, .8 * k, r) - .5) * .7
            v = np.clip((xx * nn[0] + yy * nn[1] - v0) / dl, 0, .999)
            row = np.clip(np.floor(u), 0, rows - 1)
            when = (row + np.where(row % 2 == 0, v, .999 - v)) / rows
        else:
            P = np.interp(np.linspace(0, 1, n), _u, PRESS[o["press"]])
            R = np.maximum(w / 2 * (o["spread"] + (1 - o["spread"]) * P), .7)
            when = np.full((h_, w_), .999, np.float32)
            step = max(int(w / 10), 1)
            for i in [*range(n - 1, -1, -step), 0]:     # 뒤에서부터 그려서 먼저 닿은 때가 남는다
                q = (int((X[i] - x0) * 16), int((Y[i] - y0) * 16))
                cv2.circle(when, q, int((R[i] + m) * 16), i / n, -1, shift=4)
                cv2.circle(mask, q, int(R[i] * 16), 1, -1, shift=4)
            along = when
        T = s.T[y0:y1, x0:x1]
        g = lambda z: _field(h_, w_, max(z, .05), r)
        sd = cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        sd += (g(.16 * k) - .5) * rough * 2 + (g(.03 * wet + .1 * k) - .5) * wet * 1.8
        soft = .8 + wet
        c = np.clip(sd / (2 * soft) + .5, 0, 1)
        if room < 2 and max(z.max() * out for z, out in ((c[0], y0 > 0), (c[-1], y1 < H), (c[:, 0], x0 > 0), (c[:, -1], x1 < W))) > .01:
            return s._water(rec, o, np.random.default_rng(seed * 7919 + s.seed0), 2.)        # 번진 물이 판 끝에서 곧은 선으로 잘렸다. 넓은 판에서 다시 잰다
        c = c * c * (3 - 2 * c)
        D = c * (1 + o["edge"] / (1 + wet / 3) * np.exp(-np.maximum(sd, 0) / (1.1 * k)))
        D *= 1 + o["pool"] * 2 * (g(1.1 * k) - .5)
        D *= 1 + o["grain"] * 2 * (.5 - T)
        if o["dry"] > 0:
            D *= np.clip((T - o["dry"] - (g(.5 * k) - .5) * .5) * 6 + .5, 0, 1)
        f0, f1 = o["fade"]
        D *= o["load"] * (f0 + (f1 - f0) * along)
        for z in o["resist"]:
            z_ = np.zeros((h_, w_), np.uint8)
            cv2.fillPoly(z_, [np.round((np.asarray(z, float) * k - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            D *= 1 - z_ / 255.
        a = np.log(np.maximum(np.array(c1), 2e-3))
        b = a if c2 is None else np.log(np.maximum(np.array(c2), 2e-3))
        t = np.clip(o["grade"] * along + (0 if c2 is None else o["marble"] * np.clip((g(1.6 * k) - .5) * 2.4 + .5 * (1 - o["grade"]), -1, 1)), 0, 1)
        tr = np.stack([np.exp(D * (a[i] + (b[i] - a[i]) * t)) for i in range(3)], -1).astype(np.float32)
        base["water"] = (x0, y0, x1, y1, (when * n).astype(np.int32), tr)
        return base

    def run(s, a, i0, i1):
        if "water" in a:
            if a["water"]:
                x0, y0, x1, y1, when, tr = a["water"]
                box = s.C[y0:y1, x0:x1]
                np.multiply(box, tr, out=box, where=((when >= i0) & (when < i1))[..., None])
            return
        o = a["o"]
        if a["tool"] == "mop" and i0 == 0:              # 마른 블렌딩 붓: 처음 닿은 자리의 색을 머금고 시작한다
            H, W = s.H.shape
            ix = np.clip(a["X"][0] - a["DY"][0] * a["off"] * a["hw"], 0, W - 1).astype(int)
            iy = np.clip(a["Y"][0] + a["DX"][0] * a["off"] * a["hw"], 0, H - 1).astype(int)
            a["bc"][:] = s.C[iy, ix]
        _drag(s.C, s.H, s.M, s.I, a["sid"], s.T, NOISE, a["X"], a["Y"], a["DX"], a["DY"], a["P"], i0, i1, a["off"], a["lon"], a["bc"], a["bl"],
              a["bh"], a["lift"], a["hw"], o["spread"], o["flow"], o["pick"], o["thick"], o["cover"], o["skip"], a["use"],
              a["mode"], .22, a["r0"], a["r1"])

    def dry(s, keep=.0):
        """마르기를 기다린다."""
        s.flush()
        s.log.append(("dry", keep))
        s.M *= np.float32(keep)

    def mark(s, kind, *v):
        """촬영용 메모(카메라, 속도). 그림에는 영향이 없다."""
        s.log.append((kind, *v))

    # ── 보기
    def look(s, box=None):
        """box=(x0,y0,x1,y1) 단위 좌표. 조명을 받은 BGR uint8."""
        s.flush()
        H, W = s.H.shape
        x0, y0, x1, y1 = (0, 0, W, H) if box is None else [int(round(v * s.k)) for v in box]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        sl = np.s_[y0:y1, x0:x1]
        out = np.empty((y1 - y0, x1 - x0, 3), np.uint8)
        _light(s.C[sl], s.H[sl], s.T[sl], s.M[sl], *s.finish, LUT, out)
        return out

    def view(s, name, box=None, width=1400):
        im = s.look(box)
        if im.shape[1] > width:
            im = cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
        (HERE / name).write_bytes(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())

    def sample(s, x, y, r=3):
        """캔버스에서 지금 그 자리의 색을 눈으로 읽는다."""
        s.flush()
        ix, iy, q = int(x * s.k), int(y * s.k), max(int(r * s.k), 1)
        H, W = s.H.shape
        return s.C[max(iy - q, 0):max(min(iy + q, H), 1), max(ix - q, 0):max(min(ix + q, W), 1)].reshape(-1, 3).mean(0)

    # ── 저장: 한 단계가 끝날 때마다 캔버스와 붓질 기록을 남긴다
    def save(s, stage):
        s.flush()
        d = HERE / "work"
        d.mkdir(exist_ok=True)
        np.savez(d / f"{stage}.npz", C=s.C, H=s.H, M=s.M, n=s.n)
        with open(d / f"{stage}.log", "wb") as f:
            pickle.dump(s.log, f)
        print(f"[{stage}] 획 {sum(r[0] == 's' for r in s.log)}번, 누적 {s.n}번")

    def load(s, stage):
        z = np.load(HERE / "work" / f"{stage}.npz")
        s.C, s.H, s.M, s.n, s.log = z["C"], z["H"], z["M"], int(z["n"]), []
        s.I[:] = -1
        return s

    def export(s, name):
        """원본 해상도 PNG"""
        ok, buf = cv2.imencode(".png", s.look())
        (HERE / name).write_bytes(buf.tobytes())


def easel(name="main", after=None):
    """plan.json의 canvases[name]을 이젤에 올린다. after: 이어서 그릴 앞 단계"""
    c = Canvas(**json.loads((HERE / "plan.json").read_text(encoding="utf-8"))["canvases"][name])
    return c.load(after) if after else c
