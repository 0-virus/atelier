"""덩어리와 빛: 무엇이 어디에 있고, 면이 어느 쪽을 보고, 어디가 빛이고 어디가 그늘인지 읽는다.

그림에 찍어 넣는 것이 아니라 보고 그릴 모델이다. 길은 둘이고 나오는 것(View)은 같다. 빚은 것을 본 화면에 부풀린 것을 더 얹어도 된다.
  Clay() … look(카메라)     덩어리를 cm로 더하고 깎아 빚은 다음 장면의 카메라로 본다
  View(캔버스) … dome(…)    빚지 않고 고른 윤곽 마스크를 둥글게 부풀린다(작은 인물, 연필, 목탄)
배열은 모두 캔버스 단위 (h, w)라서 poly, glance와 그대로 겹친다. 단위와 축은 figure.py와 같다: cm, x 오른쪽, y 위, z 앞.
사람의 머리와 몸 모형은 여기에 없다. 그릴 사람을 보고 그때마다 직접 빚는다. 손은 grasp.py가 그 사람의 비율과 하는 일에서 세운다."""
import copy, math
from types import SimpleNamespace
from atelier import POOL, cv2, nb, np              # atelier가 먼저다: numba 캐시 자리를 정한다
from figure import Box, Camera, Figure, _spine

__all__ = ["Clay", "View"]
TUBE, ELL, BOX, LATHE, JOIN = range(5)
STEP = 16                                           # 화면을 이 크기의 칸으로 나누고, 칸마다 볼 덩어리를 먼저 고른다
_jit = nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
_in = nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy", forceinline=True)     # 화소마다 수십 번 부르는 것


# ───────────────────────── 거리 (numba) ─────────────────────────
# Q 한 줄이 덩어리 하나: 0 이름, 1 종류, 2 붙임 1·깎음 -1(다른 이름에서 돋은 것은 크기가 그 번호 + 2), 3 풀리는 폭, 4:7 가운데, 7 감싸는 공의 반지름,
#   8:17 축(열), 17:21 치수, 21 그 이름에서(거기서 돋은 것들과의 이음까지) 가장 넓은 풀리는 폭, 22 공까지의 거리에 곱하면 어림 거리보다 늘 작은 비
# V 한 줄은 관의 마디(0:4 가운데, 4:8 곧게 이은 방향, 8:12와 12:16 휘는 정도. 넷째는 늘 굵기. 16 길이의 반, 17 감싸는 공의 반지름)
#   또는 회전체의 옆선(반지름, 높이, 반지름, 높이)
@_in
def _ease(v):
    """0~1로 자르고 양 끝을 부드럽게 한다"""
    v = min(max(v, 0.), 1.)
    return v * v * (3 - 2 * v)


@_in
def _prim(i, Q, V, dx, dy, dz, cap):
    """덩어리 하나의 겉면까지 거리(cm). 안쪽은 음수. cap보다 먼 관은 그냥 멀다고만 한다"""
    x = Q[i, 8] * dx + Q[i, 11] * dy + Q[i, 14] * dz
    y = Q[i, 9] * dx + Q[i, 12] * dy + Q[i, 15] * dz
    z = Q[i, 10] * dx + Q[i, 13] * dy + Q[i, 16] * dz
    t, a, b, c, e = Q[i, 1], Q[i, 17], Q[i, 18], Q[i, 19], Q[i, 20]
    if t == TUBE:                                       # 굽고 굵기가 변하는 관: 휜 마디마다, 축 위의 공들 가운데 가장 가까운 공
        d = cap
        for j in range(int(a), int(b)):
            H, o = V[j, 16], (x - V[j, 0], y - V[j, 1], z - V[j, 2])
            if o[0] ** 2 + o[1] ** 2 + o[2] ** 2 < (d + V[j, 17]) ** 2:
                h, lo, hi = min(max((o[0] * V[j, 4] + o[1] * V[j, 5] + o[2] * V[j, 6]) / H, -.7), .7), -2., 2.
                for _ in range(9):                      # 축 위의 가장 가까운 자리 h(-1~1)를 좁혀 간다. 곧은 마디는 한 번에 끝난다
                    p, q, r = (h * h - 1) * H / 2, (h * h - 1) * h * H / 2, (3 * h * h - 1) / 2
                    far = up = k = l = 0.
                    for c in range(3):
                        u = o[c] - V[j, 4 + c] * h * H - V[j, 8 + c] * p - V[j, 12 + c] * q                 # 축에서 본 자리
                        v = V[j, 4 + c] + V[j, 8 + c] * h + V[j, 12 + c] * r                               # 축의 방향
                        far, up, k, l = far + u * u, up + u * v, k + v * v, l + u * (V[j, 8 + c] + 3 * V[j, 12 + c] * h)
                    far = math.sqrt(far)
                    d = min(d, far - V[j, 3] - V[j, 7] * h * H - V[j, 11] * p - V[j, 15] * q)
                    up += (V[j, 7] + V[j, 11] * h + V[j, 15] * r) * far
                    lo, hi = (h, hi) if up > 0 else (lo, h)
                    p, h = h, min(max(h + up / max(k * H - l, .3 * k * H), -1.), 1.)
                    if p == h or abs(p - h) < .01 and abs(h) < 1:
                        break
                    if h <= lo or h >= hi:
                        h = (lo + hi) / 2
        return d if d < cap else 1e9
    if t == ELL:                                        # 타원체(e=2)에서 방석(e가 클수록 네모)까지
        u, v, w = abs(x) / a, abs(y) / b, abs(z) / c
        p, q, r = (u, v, w) if e == 2 else (u ** (e - 1), v ** (e - 1), w ** (e - 1))
        t = p * u + q * v + r * w + 1e-12
        s = math.sqrt(t) if e == 2 else t ** (1 / e)
        return max((s - 1) * t / (s * math.sqrt((p / a) ** 2 + (q / b) ** 2 + (r / c) ** 2) + 1e-12), -min(a, b, c))
    if t == BOX:                                        # e: 모서리의 둥근 반지름
        u, v, w = abs(x) - a + e, abs(y) - b + e, abs(z) - c + e
        return math.sqrt(max(u, 0.) ** 2 + max(v, 0.) ** 2 + max(w, 0.) ** 2) + min(max(u, v, w), 0.) - e
    r, d, inside = math.sqrt(x * x + z * z), 1e9, False   # 회전체. c: 벽 두께의 반(0이면 속이 찼다)
    for j in range(int(a), int(b)):
        u, v, p, q = V[j, 2] - V[j, 0], V[j, 3] - V[j, 1], r - V[j, 0], y - V[j, 1]
        h = min(max((p * u + q * v) / (u * u + v * v + 1e-12), 0.), 1.)
        d = min(d, (p - h * u) ** 2 + (q - h * v) ** 2)
        if (q < 0) != (q < v) and p < q / v * u:
            inside = not inside
    d = math.sqrt(d)
    return d - c if c > 0 else -d if inside else d


@_in
def _dist(x, y, z, Q, V, idx, n, wide=False):
    """(가장 가까운 겉면까지의 거리, 그 이름 번호). idx[:n]: 볼 덩어리. 이름이 같으면 차례로 붙이고 깎으며, 다르면 가까운 쪽
    wide: 납작한 타원체의 어림 거리는 멀수록 참보다 짧다. 반그늘처럼 먼 거리를 믿어야 할 때 감싸는 공까지의 거리보다 짧지 않게 한다"""
    best, who, cur, d, s1, b1, s2, b2 = 1e9, -1., -1., 1e9, -1., 1e9, -1., 1e9
    for j in range(n):
        i = idx[j]
        if Q[i, 0] != cur:
            if d < best:
                best, who = d, cur
            t = abs(Q[i, 2])
            if t > 1 and t != s1:                       # 줄기의 거리를 받아 둔다. 줄기는 돋은 것들의 바로 앞에 있고, 돋은 것에서 또 돋기도 해서(팔, 손, 손가락) 둘을 기억한다
                s1, b1, s2, b2 = t, b2 if t == s2 else d if cur == t - 2 else 1e9, s1, b1
            cur, d = Q[i, 0], 1e9
        dx, dy, dz, k = x - Q[i, 4], y - Q[i, 5], z - Q[i, 6], Q[i, 3]
        ball = math.sqrt(dx * dx + dy * dy + dz * dz) - Q[i, 7]
        if Q[i, 1] == JOIN:                             # 돋은 자리 둘레에서만 줄기와 매끈하게 잇는다
            k *= _ease(-1.6 * ball / Q[i, 7])
            if k > 1e-6:
                d = min(d, b1) - max(k - abs(d - b1), 0.) ** 2 / (4 * k)
            continue
        far = ball * (Q[i, 22] if ball > 0 else 1.)
        cap = min(d + k, best + 2 * Q[i, 21]) if Q[i, 2] > 0 else k - d if d < best + 2 * Q[i, 21] else -1e9
        if far < cap:                                   # 답을 바꾸지 못할 만큼 먼 덩어리는 건너뛴다
            e = _prim(i, Q, V, dx, dy, dz, cap)
            if wide:
                e = max(e, ball)
            if Q[i, 2] > 0:
                d = min(d, e) - max(k - abs(d - e), 0.) ** 2 / (4 * k)
            else:
                d = max(d, -e) + max(k - abs(d + e), 0.) ** 2 / (4 * k)
    return (d, cur) if d < best else (best, who)


@_jit
def _normal(p, h, g, Q, V, idx, n):
    """p에서 겉면이 보는 쪽을 g에 적는다. h: 재는 간격(cm)"""
    g[:] = 0
    for i in range(6):                                  # 축마다 앞뒤
        c, t = i // 2, h if i % 2 else -h
        p[c] += t
        g[c] += _dist(p[0], p[1], p[2], Q, V, idx, n)[0] * t
        p[c] -= t
    g /= math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) + 1e-12


@_jit
def _pick(p, e, wide, open_, Q, idx):
    """p에서 e 쪽으로 가는 다발(굵기 wide, 벌어지는 정도 open_)에 걸리는 덩어리를 idx에 적는다 -> (개수, 가장 가까운 앞면과 가장 먼 뒷면까지의 거리)"""
    n, lo, hi = 0, 1e9, 0.
    for i in range(len(Q)):
        al, q, r = 0., 0., Q[i, 7] + Q[i, 21] / Q[i, 22] + wide
        for c in range(3):
            u = Q[i, 4 + c] - p[c]
            al, q = al + u * e[c], q + u * u
        if al + r > 0 and math.sqrt(max(q - al * al, 0.)) < r + open_ * (al + r):
            idx[n] = i
            n += 1
            if Q[i, 2] > 0:
                lo, hi = min(lo, math.sqrt(q) - r), max(hi, math.sqrt(q) + r)
    return n, lo, hi


@_jit
def _march(y0, eye, E, F, reach, Q, V, I, N, P, O):
    """y0부터 한 칸 높이의 띠를 본다. E: 시선(단위 벡터) -> I: 이름 번호(1부터), N: 법선, P: 자리, O: 구석의 트임"""
    H, W = I.shape
    see, near, p, g = np.empty(len(Q), np.int64), np.empty(len(Q), np.int64), np.empty(3), np.empty(3)
    tries = 800 if (Q[:, 1] == JOIN).any() else 200     # 손날처럼 길게 스치는 윤곽에서 걸음이 모자라면 구멍이 난다. 돋은 것이 없는 옛 그림은 그대로 둔다
    for x0 in range(0, W, STEP):
        y1, x1 = min(y0 + STEP, H), min(x0 + STEP, W)
        e = E[(y0 + y1) // 2, (x0 + x1) // 2]
        n, lo, hi = _pick(eye, e, 0., STEP / F, Q, see)
        if hi == 0:
            continue
        n2 = _pick(eye, e, 0., (STEP + reach) / F, Q, near)[0]      # 구석을 볼 때는 이웃도 본다
        for y in range(y0, y1):
            for x in range(x0, x1):
                e, s, left = E[y, x], max(lo, 1.), 3
                for _ in range(tries):
                    px = s / F                          # 그 거리에서 한 단위가 몇 cm인가
                    d, who = _dist(eye[0] + e[0] * s, eye[1] + e[1] * s, eye[2] + e[2] * s, Q, V, see, n)
                    if d < .05 * px:                    # 닿았다. 지나쳤으면 되돌아오며 세 번 더 맞춘다
                        if left == 0:
                            break
                        s, left = s + d, left - 1
                    else:                               # 윤곽을 스치는 시선이 제자리걸음을 하지 않게 조금은 나아간다
                        s, left = s + max(d * .95, .3 * px), 3
                        if s > hi:
                            break
                if s > hi or d > 2 * px:
                    continue
                for c in range(3):
                    p[c] = eye[c] + e[c] * s
                _normal(p, .5 * px, g, Q, V, see, n)
                occ, t = 0., reach * px
                for _ in range(5):                      # 겉면에서 t만큼 떠도 겉면이 t보다 가까우면 그만큼 막힌 구석이다
                    occ += _ease(1 - _dist(p[0] + g[0] * t, p[1] + g[1] * t, p[2] + g[2] * t, Q, V, near, n2)[0] / t) / 5
                    t /= 2
                I[y, x], O[y, x] = int(who) + 1, 1 - occ
                for c in range(3):
                    N[y, x, c], P[y, x, c] = g[c], p[c]


@_jit
def _ray(y0, e, soft, own, N, P, px, Q, V, out):
    """띠의 점마다 e 쪽으로 쏘아 빛이 닿는 몫을 out에 적는다. soft: 빛줄기가 퍼지는 정도(그림자 가장자리가 무른 정도)"""
    H, W = own.shape
    idx, a, b, p = np.empty(len(Q), np.int64), np.empty(3), np.empty(3), np.empty(3)
    for x0 in range(0, W, STEP):
        y1, x1 = min(y0 + STEP, H), min(x0 + STEP, W)
        a[:], b[:] = 1e9, -1e9
        for y in range(y0, y1):
            for x in range(x0, x1):
                if own[y, x]:
                    for c in range(3):
                        a[c], b[c] = min(a[c], P[y, x, c]), max(b[c], P[y, x, c])
        if a[0] > b[0]:
            continue
        R = math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) / 2
        n, _, far = _pick((a + b) / 2, e, R, soft / math.sqrt(1 - soft * soft) if soft < 1 else 1e9, Q, idx)     # 반그늘을 바꿀 수 있는 것은 빠짐없이. 빠지면 칸마다 계단이 진다
        for y in range(y0, y1):
            for x in range(x0, x1):
                if not own[y, x] or N[y, x, 0] * e[0] + N[y, x, 1] * e[1] + N[y, x, 2] * e[2] <= 0:
                    continue
                v = 1.
                t = h = px[y, x]
                for c in range(3):
                    p[c] = P[y, x, c] + N[y, x, c] * h
                for _ in range(200):
                    d = _dist(p[0] + e[0] * t, p[1] + e[1] * t, p[2] + e[2] * t, Q, V, idx, n, True)[0]
                    v = min(v, d / (soft * t))
                    t += max(d * .95, .5 * h + .01 * t)
                    if v <= 0 or t > far:
                        break
                out[y, x] = _ease(v)


@_in
def _rise(n, e, E):
    """겉면(법선 n, 시선 E)에서 e 쪽 빛이 떠오르는 기울기. 음수면 등진 면"""
    return (n[0] * e[0] + n[1] * e[1] + n[2] * e[2]) / max(-n[0] * E[0] - n[1] * E[1] - n[2] * E[2], .01)


@_jit
def _sweep(y0, e, ex, ey, ez, soft, far, I, h, B, E, out):
    """높이 지도 h(단위) 위로 빛을 far까지 쏘아, 솟은 데에 막힌 만큼 out을 줄인다. (ex, ey): 화면에서 빛 쪽, ez: 보는 이 쪽, I: 이름 번호(부풀린 것은 음수)
    부풀린 것은 화면과 나란한 판에 놓여 있다. 뒤에서 오는 빛이 판 밑으로 빠지면 더는 막히지 않는다.
    빚은 것의 높이는 제 겉면(B: 주름 잡기 전의 법선, E: 시선)에서 솟은 만큼이다. 겉면끼리 가리는 것은 _ray가 보았으니 여기서는 제 주름과 앞에 얹은 것만 본다"""
    H, W = h.shape
    top, L = h.max(), math.hypot(ex, ey) + 1e-9
    for y in range(y0, min(y0 + STEP, H)):
        for x in range(W):
            me, v, s = I[y, x], 1., 1.5
            up = _rise(B[y, x], e, E[y, x]) if me > 0 else ez
            if me == 0 or me > 0 and up <= 0:
                continue
            k = 1 + up / L * s                          # 제 겉면에서 떠 있는 높이. 굽은 면에서는 가면서 기울기가 달라지지만 낮아지지는 않는다
            while v > 0 and s < far:
                p, q, g = y + ey / L * s, x + ex / L * s, h[y, x] + 1 + ez / L * s
                i, j = int(p), int(q)
                if p < 0 or q < 0 or i > H - 2 or j > W - 2 or (g > top or g < 0) and (me < 0 or h[y, x] + k > top):
                    break
                p, q = p - i, q - j
                z = (1 - p) * ((1 - q) * h[i, j] + q * h[i, j + 1]) + p * ((1 - q) * h[i + 1, j] + q * h[i + 1, j + 1])
                lo, hi = min(I[i, j], I[i, j + 1], I[i + 1, j], I[i + 1, j + 1]), max(I[i, j], I[i, j + 1], I[i + 1, j], I[i + 1, j + 1])
                gap, w = 1e9, soft
                if lo == me and hi == me and me > 0:    # 광원이 제 겉면의 지평선에 걸리면 남은 만큼만 가린다
                    gap, w, up = h[y, x] + k - z, min(soft, k * L * L / s), max(_rise(B[i, j], e, E[i, j]), 0.)
                elif lo < 0 < g or me < 0 and ez >= 0:
                    gap = g - z
                v = min(v, max(gap * L * L / (w * s), s / far))      # 빛줄기에서 떨어진 각도. far 가까이의 것은 덜 막는다
                go = 1 + s * (.04 + 6 / far)
                s, k = s + go, k + up / L * go
            out[y, x] *= _ease(v)


@_jit
def _snap(P, h, Q, V):
    """점마다 가장 가까운 겉면으로 옮긴다"""
    idx, g = np.arange(len(Q)), np.empty(3)
    for i in range(len(P)):
        for _ in range(8):
            d = _dist(P[i, 0], P[i, 1], P[i, 2], Q, V, idx, len(idx))[0]
            _normal(P[i], h, g, Q, V, idx, len(idx))
            P[i] -= g * d


@_jit
def _gaps(P, Q, V, out):
    """점마다 가장 가까운 겉면까지의 거리"""
    idx = np.arange(len(Q))
    for i in range(len(P)):
        out[i] = _dist(P[i, 0], P[i, 1], P[i, 2], Q, V, idx, len(idx))[0]


def _bands(f, h, *a):
    """띠마다 나누어 한꺼번에 돌린다. 띠끼리 서로 건드리지 않으므로 순서와 상관없이 결과가 같다"""
    list(POOL.map(lambda y: f(y, *a), range(0, h, STEP)))


def _within(name, names, kin):
    """name이 names 가운데 하나이거나 거기에 딸린 것인가"""
    while name and name not in names:
        name = kin.get(name)
    return name is not None


def _curve(pts, n):
    """점들을 매끈하게 지나는 선"""
    from hand import cr                                 # hand가 이 파일을 불러오므로 쓸 때 부른다
    p = np.atleast_2d(np.asarray(pts, float))
    return cr(p, n, closed=False) if len(p) > 2 else p[[0, -1]]


# ───────────────────────── 빚기 ─────────────────────────
class Clay:
    """흙. 이름이 같은 덩어리는 넣은 순서대로 매끈하게 붙고, cut=True면 그때까지 붙은 것을 깎는다. 이름이 다르면 따로 놓인다.
    모든 덩어리의 선택값: k 이웃과 풀리는 폭(cm. 안 주면 가장 얇은 반지름의 1/3), cut 깎기, both x=0을 사이에 두고 좌우에 함께."""

    def __init__(s):
        s.rows, s.segs, s.kin, s.O, s.R = [], [], {}, np.zeros(3), np.eye(3)

    # ── 자리
    def on(s, who, what=(0, 0, 0)):
        """자리를 옮긴 손. 이 손으로 붙이는 덩어리의 좌표는 그 자리에서 잰 cm가 된다(흙은 같은 흙이다).
        on(인물, "chest"): 점 이름은 sc.xy와 같다. 축은 (인물의 왼쪽, 위, 앞)이고 팔다리는 관절에서 -y로 뻗는다. 머리 한가운데는 "head_c"
        on((x, y, z), (숙임, 왼쪽으로 돌림, 왼쪽으로 기울임)): 지금 자리에서 그만큼 옮기고 돌린다"""
        q = copy.copy(s)
        if isinstance(who, Figure):
            J, near = who.joints(), dict(palm="wrist", fingertip="wrist", thumbtip="wrist", heel="ankle", toe="ankle").get(what[2:])
            q.O, q.R = who.points()[what], J[what if what in J else what[:2] + near if near else "head"][1]
        else:
            q.O, q.R = s.world(who), s.R @ _spine(*what)
        return q

    def world(s, p):
        """이 자리의 좌표 -> 장면 좌표. sc.cam.project(h.world(점들))이면 캔버스 좌표"""
        return s.O + np.asarray(p, float) @ s.R.T

    def local(s, p):
        """장면 좌표 -> 이 자리의 좌표. h.local(v.p)면 화소마다의 자리라서 '여기서 몇 cm 위'처럼 구역을 나눌 수 있다"""
        return (np.asarray(p, float) - s.O) @ s.R

    # ── 덩어리
    def _put(s, name, t, c, T, size, ball, thin=0., k=None, cut=False, both=False):
        for M in (np.eye(3), np.diag([-1., 1, 1]))[:1 + both]:
            R = s.R @ M
            s.rows.append([name, t, -1 if cut else 1, max(thin / 3 if k is None else k, 1e-6), *(s.O + R @ c), ball, *(R @ T).ravel(), *size])
        return s

    def ell(s, name, c, r, turn=(0, 0, 0), p=2., **o):
        """타원체. c: 가운데, r: 반지름(하나 또는 셋), turn: (숙임, 돌림, 기울임) 도, p: 2보다 키우면 방석처럼 네모져진다"""
        r = np.broadcast_to(np.asarray(r, float), 3)
        return s._put(name, ELL, np.asarray(c, float), _spine(*turn), [*r, p], r.max() * 3 ** (.5 - 1 / p), r.min(), **o)

    def box(s, name, c, size, turn=(0, 0, 0), round=0., **o):
        """상자. c: 가운데, size: (너비, 높이, 깊이), round: 모서리의 둥근 반지름"""
        a = np.asarray(size, float) / 2
        return s._put(name, BOX, np.asarray(c, float), _spine(*turn), [*a, round], np.linalg.norm(a), a.min(), **o)

    def tube(s, name, pts, r, flat=None, **o):
        """점들을 매끈하게 지나는 관. r: 굵기(반지름) 하나 또는 점마다. 두 점이면 양 끝이 둥근 막대(캡슐)
        flat=((x, y, z), 배): 단면이 그쪽으로 그 배(1 이상)만큼 넓은 타원이 된다(손목, 손가락, 띠)"""
        P, T = np.c_[np.asarray(pts, float), np.broadcast_to(np.asarray(r, float), len(pts))], np.eye(3)
        if flat:                                        # 그쪽으로 눌러 둔 자리에서 둥근 관을 빚는다. 거리는 참보다 짧게 나올 뿐이다
            e = np.asarray(flat[0], float)
            e, wide = e / np.linalg.norm(e), max(float(flat[1]), 1.)
            T = T + (1 / wide - 1) * np.outer(e, e)
            P[:, :3] = P[:, :3] @ T
        P = _curve(P, 40)
        thin = P[:, 3] < np.min(r)
        P[thin, 3] = np.min(r)                          # 이은 선이 고른 굵기보다 가늘어지지 않게
        c, i, u = (P[:, :3].min(0) + P[:, :3].max(0)) / 2, len(s.segs), np.diff(P, axis=0)
        ball = lambda q, c: (np.linalg.norm(q[:, :3] - c, axis=1) + q[:, 3]).max()
        u /= np.linalg.norm(u, axis=1)[:, None] + 1e-9
        w = np.degrees(np.cumsum(np.r_[0, np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1))]))
        q = np.unique(np.r_[0:len(P):40, len(P) - 1, np.flatnonzero(np.diff(w // 30)) + 1, np.flatnonzero(np.diff(thin)) + 1])     # 고른 점마다, 또 30도 꺾일 때마다 한 마디
        for a, b in zip(q[:-1], q[1:]):
            m, v, h = (P[a] + P[b]) / 2, P[b] - P[a], np.linspace(-1, 1, b - a + 1)[:, None]
            L = np.linalg.norm(v[:3]) + 1e-9
            k = np.linalg.lstsq((h * h - 1) * np.c_[h * 0 + 1, h] * L / 4, P[a:b + 1] - m - v * h / 2, rcond=None)[0]      # 구간이 3차 곡선이라 어림 없이 맞는다
            s.segs.append([*m - [*c, 0], *v / L, *k[0], *k[1], L / 2, ball(P[a:b + 1], m[:3])])
        if flat:
            C = P[:, :3] @ np.linalg.inv(T)             # 누르기 전의 자리
            c, far = np.linalg.solve(T, c), wide - 1
            return s._put(name, TUBE, c, T, [i, len(s.segs), 0, far], (np.linalg.norm(C - c, axis=1) + P[:, 3] * wide).max(), P[:, 3].min(), **o)
        return s._put(name, TUBE, c, T, [i, len(s.segs), 0, 0], ball(P, c), P[:, 3].min(), **o)

    def sprout(s, name, stem, at=None, r=2., k=.6):
        """name을 stem에 딸린 것으로 둔다: stem을 부르면(v.mask, gap, clash) 함께 나온다. 한 몸이면서 따로인 것(손가락, 가지, 꽃잎)에 쓴다
        at: 돋은 자리. 거기서 r(cm) 안에서만 stem과 매끈하게 이어지고, 먼 데서 stem이나 이웃과 맞닿아도 녹아 붙지 않는다. 안 주면 그냥 얹힌다(손톱)"""
        s.kin[name] = stem
        return s if at is None else s._put(name, JOIN, np.asarray(at, float), np.eye(3), [0, 0, 0, 0], r, k=k)

    def add(s, item, name=None):
        """장면의 물건(상자, 회전체, 묶음)을 제 이름으로 함께 세운다. 그래야 서로 가리고 그림자를 드리운다. 사람은 직접 빚는다"""
        name = name or item.name
        for it in getattr(item, "items", ()):
            s.add(it, name)
        w = copy.copy(s)
        w.O, w.R = np.zeros(3), np.eye(3)               # 물건은 늘 장면 좌표에 있다
        if isinstance(item, Box):
            w._put(name, BOX, item.at + [0, item.size[1] / 2, 0], item.R, [*item.size / 2, 0], np.linalg.norm(item.size) / 2)
        elif hasattr(item, "profile"):
            p, i = item.profile, len(s.segs)
            p = np.vstack([[0, p[0, 1]], p, [0, p[-1, 1]]])
            if item.open:                               # 넓은 쪽이 뚫려 있다(그릇은 위, 우산은 아래)
                p = p[1:] if p[1, 0] > p[-2, 0] else p[:-1]
            s.segs += np.c_[p[:-1], p[1:], np.zeros((len(p) - 1, 14))].tolist()
            w._put(name, LATHE, item.at, item.R, [i, len(s.segs), .25 if item.open else 0, 0], np.hypot(*p.T).max() + 1)
        return s

    def _pack(s, rows):
        """덩어리들 -> 이름들, 셈할 표 Q, 관의 마디 V"""
        names = list(dict.fromkeys(r[0] for r in rows))
        rows = [r for r in rows if r[1] != JOIN or s.kin[r[0]] in names]                                               # 줄기를 빼고 부르면 이을 것도 없다
        stem = {r[0]: s.kin[r[0]] for r in rows if r[1] == JOIN}
        line = lambda n: [n, *(q for k in names if stem.get(k) == n for q in line(k))]                                 # 돋은 것은 줄기 바로 뒤에 모은다
        names = [q for n in names if n not in stem for q in line(n)]
        Q = np.array([[names.index(r[0]), *r[1:]] for r in sorted(rows, key=lambda r: (names.index(r[0]), r[1] == JOIN))], float).reshape(-1, 21)     # 이름끼리 모으되 그 안에서는 넣은 순서
        if len(Q):
            i, up = Q[:, 0].astype(int), np.array([names.index(stem[n]) if n in stem else -1 for n in names])
            Q[:, 2] *= up[i] + 2                        # 줄기가 없으면 1 그대로다
            wide = np.array([Q[(i == n) | (up[i] == n) & (Q[:, 1] == JOIN), 3].max() for n in range(len(names))])                   # 돋은 것들이 이어지는 폭까지
            Q = np.c_[Q, wide[i], [q[17:20].min() / q[7] if q[1] == ELL else 1 / (1 + q[20]) if q[1] == TUBE else 1 for q in Q]]
        return names, Q, np.array(s.segs or [[0.] * 18], float)

    def gap(s, *names):
        """그 이름들의 겉면까지 거리(cm)를 재는 자를 돌려준다: 장면 좌표의 점들 (…, 3) -> (…). 안쪽은 음수다. 이름을 안 주면 지금까지 붙인 모든 것"""
        _, Q, V = s._pack(s.pick(*names) if names else s.rows)
        def far(P):
            P, d = np.asarray(P, float), np.full(np.shape(P)[:-1], 1e9)
            p, q = np.ascontiguousarray(P).reshape(-1, 3), d.reshape(-1)
            if len(Q):
                list(POOL.map(lambda i: _gaps(p[i:i + 1024], Q, V, q[i:i + 1024]), range(0, len(p), 1024)))
            return d
        return far

    def clash(s, a, b):
        """이름(들) a와 b가 서로 파고든 깊이 deep(cm. 음수면 떨어진 거리), 가장 깊은(가까운) 자리 at, a를 그만큼 옮기면 풀리는 쪽 away(단위 벡터)"""
        A, B = (s.gap(*np.atleast_1d(n)) for n in (a, b))
        f = lambda p: (lambda u, v: np.maximum(u, v) + .05 * np.minimum(u, v))(A(p), B(p))          # 두 겉면에서 함께 깊은 자리를 찾는다. 떨어져 있으면 한가운데
        p = s.core(s.pick(*np.atleast_1d(a), *np.atleast_1d(b)))[0]                                 # 덩어리마다 속의 점들에서 떠나 걸음을 줄여 간다
        if not len(p):
            return SimpleNamespace(deep=-1e9, at=np.zeros(3), away=np.zeros(3))
        p = p[np.argsort(f(p), kind="stable")[:40:2]]
        d = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], float)
        h = max(float(np.abs(f(p)).min()), 1.)
        while h > .01:
            q = p[:, None] + d * h
            v = f(q)
            i = v.argmin(1)
            p = q[np.arange(len(p)), i]
            if (i == 13).all():
                h /= 2
        c = p[f(p).argmin()]
        e = np.eye(3) * .02
        n = lambda c: B(c + e) - B(c - e) - A(c + e) + A(c - e)
        n = n(c) if np.linalg.norm(n(c)) > .01 else n(c + [.03, .05, .04])                         # 한가운데에 박히면 어느 쪽으로든 나간다
        return SimpleNamespace(deep=float(-A(c) - B(c)), at=c, away=n / (np.linalg.norm(n) + 1e-12))

    def core(s, rows):
        """덩어리들의 속에 든 점들(장면 좌표)과 그 점에서 겉면까지의 살(cm, 어림)"""
        out, t = [np.zeros((0, 4))], np.linspace(-.8, .8, 5)[:, None]
        for r in rows:
            c, T, h = np.array(r[4:7]), np.array(r[8:17]).reshape(3, 3), np.array([[-.7], [0], [.7]])
            if r[2] < 0 or r[1] == JOIN:
                continue
            if r[1] == TUBE:
                g = np.array(s.segs[int(r[17]):int(r[18])])[:, None]
                q, w = g[..., :3] + g[..., 4:7] * g[..., 16:17] * h, g[..., 3:4] + g[..., 7:8] * g[..., 16:17] * h
                q, w = c + q.reshape(-1, 3) @ np.linalg.inv(T), w.reshape(-1, 1)
            elif r[1] == LATHE:
                g = np.array(s.segs[int(r[17]):int(r[18])])
                q, w = c + g[:, 1:2] * T[:, 1], g[:, :1]
            else:
                q, w = c + np.vstack([t * r[17 + i] * T[:, i] for i in range(3)]), np.tile(min(r[17:20]) * np.sqrt(1 - t * t), (3, 1))
            out.append(np.c_[q, w])
        out = np.vstack(out)
        return out[:, :3], out[:, 3]

    def pick(s, *names):
        """그 이름들과 거기에 딸린 것들의 덩어리"""
        return [r for r in s.rows if _within(r[0], names, s.kin)]

    def look(s, cam):
        """그 장면의 카메라(sc.cam)로 본 모습"""
        v = View(cam)
        v.kin, (v.names, *clay) = s.kin, s._pack(s.rows)
        if s.rows:
            v.clay, E = clay, v.ray / np.linalg.norm(v.ray, axis=-1, keepdims=True)
            _bands(_march, len(E), v.cam.eye, E, v.cam.F, v.reach, *v.clay, v.id, v.n, v.p, v.open)
            v.own, v.bare = v.id > 0, v.n.copy()
        return v


# ───────────────────────── 본 것 ─────────────────────────
class View:
    """본 것. id: 보이는 이름의 번호(0은 빈 곳, 이름은 names[번호 - 1]), n: 면이 보는 쪽(장면 좌표의 단위 벡터),
    p: 자리(cm), open: 빚은 구석의 트임(0 막힘~1), h: 부풀린 높이(단위). 모두 고쳐 써도 된다.
    View(캔버스)나 View(장면)은 빈 화면이다. 캔버스를 주면 장면 좌표는 화면 한가운데에서 잰 (오른쪽, 위, 보는 이 쪽)이고 단위는 캔버스 단위다."""

    def __init__(s, c):
        c, far = getattr(c, "cam", c), 1e5              # 캔버스만 주면 아주 멀리서 본 카메라: 1cm가 한 단위로 보인다
        s.cam = c = c if isinstance(c, Camera) else Camera(c.w, c.h, (0, 0, far), (0, 0, 0), 36 * far / max(c.w, c.h))
        h, w = int(c.h), int(c.w)
        s.names, s.kin, s.id, s.clay, s.own = [], {}, np.zeros((h, w), np.int32), None, np.zeros((h, w), bool)
        s.n, s.p = np.zeros((2, h, w, 3), np.float32)
        s.bare = s.n                                    # 주름을 잡기 전의 빚은 면
        s.h, s.open = np.zeros((h, w), np.float32), np.ones((h, w), np.float32)
        s.reach = .05 * max(h, w)                       # 구석의 그늘이 번지는 거리(단위)
        s.ray = c.f + ((np.arange(w) + .5 - c.cx) / c.F)[None, :, None] * c.r - ((np.arange(h) + .5 - c.cy) / c.F)[:, None, None] * c.u   # 화소마다의 시선

    def mask(s, *names):
        """그 이름들과 거기에 딸린 것이 보이는 자리(bool). 이름을 안 주면 무엇이든 있는 자리"""
        return np.isin(s.id, [i + 1 for i in s._at(names)]) if names else s.id > 0

    def _at(s, names):
        """이름들과 거기에 딸린 것들의 자리. 없는 이름이면 ValueError"""
        return [i for n in names for i in [i for i, q in enumerate(s.names) if _within(q, [n], s.kin)] or [s.names.index(n)]]

    # ── 가벼운 길: 윤곽을 부풀리고 주름을 잡는다
    def dome(s, name, m, r, behind=()):
        """마스크 m을 가장자리에서 r(단위)까지 둥글게 부풀려 지금까지의 것 앞에 놓는다. 폭이 r의 두 배보다 좁으면 통째로 둥글다. 먼 것부터 부른다.
        behind: 그 앞에 그대로 둘 이름들(천 앞에 온 것). 가려지지 않고 새 면 위에 그림자를 드리운다. m은 그 밑까지 이어서 준다
        몸에 붙는 얇은 것(띠, 앞자락)은 부풀리지 말고 그 가장자리에 fold를 잡는다"""
        ys, xs = np.nonzero(m)
        if not len(xs):
            return s
        front = s.mask(*np.atleast_1d(behind)) if len(behind) else np.zeros(s.id.shape, bool)
        if name not in s.names:
            s.names.append(name)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        j = int(math.log2(max(min(r / 3, (y1 - y0) / 4, (x1 - x0) / 4), 1)))
        w, c, e = np.s_[y0:y1, x0:x1], s.cam, 2 << j                       # 가장 성긴 격자의 두 칸만큼 여백을 둔다. 화면 끝에서 잘린 면은 밖으로 이어진다
        u = _puff(cv2.copyMakeBorder((m > 0).astype(np.float32), e, e, e, e, cv2.BORDER_REPLICATE)[y0:y1 + 2 * e, x0:x1 + 2 * e], r, j)
        uy, ux = (q[e:-e, e:-e, None] for q in np.gradient(u))
        m, z = (m[w] > 0) & ~front[w], np.sqrt(u[e:-e, e:-e])
        if not m.any():
            return s
        n = uy * c.u - ux * c.r - 2 * z[..., None] * c.f                   # 높이 z = √u의 기울기
        s.n[w][m] = (n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9))[m]
        s.h[w][m] = s.h[w][m].max() + z[m].max() + z[m]                    # 뻣뻣한 덩어리로 보고, 아래 것의 가장 높은 데에 등을 대고 떠 있게 한다
        s.p[w][m] = (c.eye + s.ray[w] * c.depth(c.target))[m]
        s.id[w][m], s.own[w][m], s.open[w][m] = s.names.index(name) + 1, False, 1
        if front.any():                                                    # 앞의 것은 새 면의 꼭대기에 제 반두께만큼 떠 있다
            s.h[front] += max(s.h[w][m].max() + cv2.distanceTransform(np.uint8(front), cv2.DIST_L2, 5).max() - s.h[front].min(), 0)
        return s

    def fold(s, where, pts, w, k, lean=0.):
        """화면에서 고른 선을 따라 솟은 주름(k>0)이나 팬 주름(k<0)을 잡는다. 점 하나면 혹이나 옴폭한 자리다. where: 이름이나 마스크(그 안에만)
        w: 폭(단위), k: 높이 ÷ 폭(.2 은은함, 1 깊음). 둘 다 점마다의 목록도 되고, k가 값 하나면 양 끝에서 스러진다.
        lean: 진행 방향의 오른쪽으로 쏠린 정도(-1~1). 쏠린 쪽이 가파르다"""
        m, C, t = where if isinstance(where, np.ndarray) else s.mask(where), _curve(pts, 8), np.linspace(0, 1, 65)
        W, K = (np.interp(t, np.linspace(0, 1, np.size(v)), np.ravel(v)) for v in (w, k))
        if np.ndim(k) == 0 and np.ptp(C, axis=0).any():
            K = K * np.maximum(np.sin(np.pi * t), 0) ** .6
        e = 3 * W.max() * (1 + abs(lean))
        x0, y0 = np.maximum(np.floor(C.min(0) - e), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(C.max(0) + e), m.shape[::-1]).astype(int)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return s
        q, (y, x) = np.s_[y0:y1, x0:x1], np.mgrid[y0:y1, x0:x1] + .5
        D, S, T = np.full((3, *x.shape), 1e9)                              # 선까지의 거리, 어느 쪽인가(오른쪽 1 ~ 왼쪽 -1. 끝을 돌며 이어진다), 가장 가까운 자리(0~1)
        for j, (p, u) in enumerate(zip(C, np.diff(C, axis=0))):
            a, b, l = x - p[0], y - p[1], np.hypot(*u) + 1e-9
            g = np.clip((a * u[0] + b * u[1]) / l ** 2, 0, 1)
            d = np.hypot(a - g * u[0], b - g * u[1])
            i = d < D
            D[i], S[i], T[i] = d[i], ((b * u[0] - a * u[1]) / (l * d + 1e-9))[i], (j + g[i]) / (len(C) - 1)
        wd = np.interp(T, t, W)
        z = np.interp(T, t, K) * wd * np.exp(-(D / (wd * (1 - lean * S))) ** 2)
        gy, gx = np.gradient(cv2.GaussianBlur(z, (0, 0), max(W.mean() * .2, .5)))
        m, n = (m[q] > 0) & (s.id[q] > 0), s.n[q]
        g = gx[..., None] * s.cam.r - gy[..., None] * s.cam.u
        g = n - g + (g * n).sum(-1, keepdims=True) * n                     # 겉면을 따라 잰 기울기만큼 면을 튼다
        n[m] = (g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9))[m]
        s.h[q][m] += z[m]
        return s

    # ── 읽기
    def grain(s, axis, turn):
        """겉면을 따라가는 결이 화면에서 뻗는 각도(라디안). axis: 장면 좌표의 방향 하나 또는 (h, w, 3), turn: 0이면 축을 따라, 90이면 축을 감아 돌고 그 사이는 비스듬하다"""
        c, a = s.cam, np.asarray(axis, float)
        n = np.where(s.id[..., None] > 0, s.n, -c.f)
        t = a - (n * a).sum(-1, keepdims=True) * n
        t = math.cos(math.radians(turn)) * t + math.sin(math.radians(turn)) * np.cross(n, t)
        t = t - (t @ c.f)[..., None] * s.ray                               # 시선 쪽 몫은 화면에 보이지 않는다
        return np.arctan2(-(t @ c.u), t @ c.r).astype(np.float32)

    def seen(s, pts, *names):
        """장면 좌표의 점들을 지나는 선을 빚은 겉면에 앉혀, 보이는 구간들만 캔버스 좌표로 돌려준다(솔기, 무늬, 눈꺼풀, 소맷부리). 하나씩 line이나 c.stroke에 넣는다
        names: 그 이름의 겉면에만 앉힌다. 안 주면 가장 가까운 겉면이라 맞닿은 옆의 것에 앉기도 한다"""
        C, c = _curve(pts, 12), s.cam
        L, px = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))], c.depth(C).mean() / c.F
        t = np.linspace(0, L[-1], int(np.clip(L[-1] / px, 2, 3000)))
        P = np.stack([np.interp(t, L, q) for q in C.T], -1)
        if s.clay:
            Q, V = s.clay
            _snap(P, px / 2, Q[np.isin(Q[:, 0], s._at(names))] if names else Q, V)
        xy, z = c.project(P), np.where(s.own & s.mask(*names), c.depth(s.p), 0).astype(np.float32)
        ok = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy < z.shape[::-1]).all(1)
        x, y = np.where(ok[:, None], xy, 0).astype(int).T
        ok &= c.depth(P) < cv2.dilate(z, np.ones((3, 3), np.uint8))[y, x] + 2 * px
        return [xy[q] for q in np.split(np.arange(len(P)), np.flatnonzero(np.diff(ok)) + 1) if ok[q[0]] and len(q) > 2]

    def light(s, toward, size, around, fill):
        """빛을 읽는다. toward: 주광이 오는 쪽(장면 좌표), size: 광원의 크기(도. 해 .5, 창 40, 흐린 하늘 120),
        around: 둘레빛이 오는 쪽(길이 1이면 등진 면은 0, (0, 0, 0)이면 어느 쪽이나 같다), fill: 둘레빛의 몫(0~1).
        돌려주는 것은 모두 0(그늘)~1(빛)인 (h, w): key 면이 주광을 보는 정도, hit 주광이 닿는 몫(0은 가려진 자리), amb 둘레빛(구석은 어둡다),
        lit 셋을 합친 빛의 양. 눈에 보이는 밝기로 바꾸려면 lit ** .45쯤"""
        d, a, half, num = np.asarray(toward, float), np.asarray(around, float), math.radians(min(size, 178) / 2), 1 if size < 4 else 9 if s.own.any() else 12
        d = d / np.linalg.norm(d)
        dirs = _cone(d, half, num)                      # 넓은 광원은 여러 방향에서 오는 빛의 평균이다
        key, hit = s._shine(dirs, max(math.tan(min(2 * half / math.sqrt(num), 1.4)), 1e-3), 1e9, s.own.any())
        sky = s._shine(_cone(-s.cam.f, 1.4, 16), .15, s.reach, False)[1] ** 3 if s.h.any() else 1         # 부풀린 면의 트임: 보는 이 쪽 하늘이 보이는 만큼
        amb = s.mask() * s.open * sky * np.maximum(1 + s.n @ a, 0) / (1 + np.linalg.norm(a))
        key, hit, amb = s._rim(np.minimum(key / (dirs @ d).sum(), 1), hit, amb.astype(np.float32))
        return SimpleNamespace(key=key, hit=hit, amb=amb, lit=np.clip(key * hit * (1 - fill) + amb * fill, 0, 1).astype(np.float32))

    def _rim(s, *maps):
        """윤곽의 맨 바깥 화소에 같은 이름의 바로 안쪽 값을 잇는다. 둥근 면은 거기서 돌아서므로 윤곽이 화소를 어디서 자르느냐에 따라 값이 튀고, 문턱으로 자르면 점이 된다"""
        a, k = s.id.astype(np.float32), np.ones((3, 3), np.uint8)
        edge = cv2.dilate(a, k) != cv2.erode(a, k)
        near = lambda x: cv2.boxFilter(np.where(edge, 0, x).astype(np.float32), -1, (3, 3), normalize=False)
        n = near(s.id > 0)
        return [np.where(edge & (s.id > 0) & (n > 0), near(x) / np.maximum(n, 1), x) for x in maps]

    def _shine(s, dirs, soft, far, solid):
        """그 방향들에서 오는 빛을 (면이 보는 정도의 합, 그 가운데 막히지 않고 닿는 몫)"""
        c, (key, got) = s.cam, np.zeros((2, *s.id.shape), np.float32)
        px, I = (np.linalg.norm(s.p - c.eye, axis=-1) / c.F).astype(np.float32), np.where(s.own, s.id, -s.id)
        for e in dirs:
            v, q = np.ones(s.id.shape, np.float32), np.maximum(s.n @ e, 0).astype(np.float32)
            if solid:
                _bands(_ray, len(v), e, soft, s.own, s.n, s.p, px, *s.clay, v)
            if s.h.any():
                _bands(_sweep, len(v), e, e @ c.r, -(e @ c.u), -(e @ c.f), soft, far, I, s.h, s.bare, s.ray, v)
            key += q
            got += q * v
        return key, got / np.maximum(key, 1e-6)


def _cone(d, half, n):
    """d를 가운데 두고 half(라디안) 안에 고르게 흩은 방향 n개"""
    if n == 1:
        return d[None]
    a = np.cross(d, np.eye(3)[np.abs(d).argmin()])
    c, t = 1 - (np.arange(n) + .5) / n * (1 - math.cos(half)), np.arange(n) * math.pi * (3 - 5 ** .5)
    return c[:, None] * d + (np.sqrt(1 - c * c) / np.linalg.norm(a))[:, None] * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * np.cross(d, a))


def _puff(m, r, j):
    """부푼 높이의 제곱. 좁은 데는 반원, 넓은 데는 높이 r에서 평평해진다(∇²u = 2(u / r² - 1), 가장자리에서 0). 한 칸이 2^j인 성긴 격자부터 촘촘한 격자로 풀어 간다"""
    u, r, cross = None, max(r, .3), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)
    for j in range(j, -1, -1):
        size = max(m.shape[1] >> j, 1), max(m.shape[0] >> j, 1)
        q = (cv2.resize(m, size, interpolation=cv2.INTER_AREA) > .5).astype(np.float32)
        u = q * 0 if u is None else cv2.resize(u, size, interpolation=cv2.INTER_LINEAR)
        for _ in range(20 << min(j, 4)):                # 성긴 격자는 값이 싸니 거기서 많이 푼다
            u = (cv2.filter2D(u, -1, cross, borderType=cv2.BORDER_REPLICATE) + 2 * 4 ** j) / (4 + 2 * 4 ** j / r ** 2) * q
    return u
