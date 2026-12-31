"""손: 그 사람의 비율로 뼈대를 세우고, 물건의 겉면에 닿을 때까지 굽히고, 살을 붙이고, 겹친 데를 재고, 손만 크게 본다.

  손 = Hand(length=…, breadth=…, thick=…)       그 사람의 손. 두 손이 같은 값을 쓴다
  g = 손.on("l", 인물)                            왼손. 팔이 따라온다. 인물을 안 주면 손만 선다
  g.seat(…) g.tips(…) g.place(…)                 앉힌다: 손바닥을 겉면에 / 손끝을 고른 점에 / 손목을 고른 자리에
  g.wrap() g.bend(…) g.touch(…)                  닿을 때까지 굽힌다 / 관절 각도를 직접 준다 / 쥔 채로 손가락 하나만 다른 것에 댄다
  g.flesh(이름) g.check() g.peek(sc) g.lines(v)    살을 붙인다 / 겹침과 틈을 잰다 / 손만 크게 본다 / 칠할 때 그을 선

손의 자리표는 손목 한가운데에서 잰 (엄지 쪽, 손끝 쪽, 손등 쪽) cm이고 두 손이 같다(오른손은 거울에 비춰 놓는다).
정해진 자세는 없다. 자세는 무엇에 어떻게 닿는지에서, 비율은 그 사람에게서 나온다."""
import copy, itertools, math
from types import SimpleNamespace
from hand import *
from figure import LIMITS, SWING_MAX, Camera, _M, _r, _rot

__all__ = ["Hand"]
DIGITS = ("thumb", "index", "middle", "ring", "little")
KO = ("엄지", "검지", "중지", "약지", "새끼")

# 기준 손(cm): 여성 평균. 길이 17.93, 너비 7.70, 두께 2.77, 손목 너비 5.82(Garrett 1970, 미 공군 여성 211명). 남성의 표로 셈해도 길이의 비율은 3% 안에서 같다
SIZE = np.array([7.70, 17.93, 2.77])
# 마디뼈의 길이(X선, 여 136명. 일본 국립과학박물관 Bulletin D 43, 2017). 관절마다 .1을 더한다. 엄지의 첫 줄은 손허리뼈
BONE = np.array([(4.34, 2.92, 1.98), (3.94, 2.17, 1.59), (4.39, 2.61, 1.70), (4.08, 2.46, 1.75), (3.19, 1.63, 1.56)]) + (.1, .1, 0)
# 손마디(엄지는 손목 쪽 관절)의 자리. 손끝의 자리가 Garrett의 갈라지는 자리와 손가락 길이에 맞는다. 높낮이와 엄지는 어림
ROOT = np.array([(2.05, 1.85, -.75), (2.90, 8.42, -.02), (.95, 8.62, .16), (-1.00, 8.18, .02), (-2.84, 7.20, -.38)])
# 살까지의 반폭과 반두께: 뿌리, 첫마디, 둘째 관절, 가운데 마디, 끝 관절, 지문, 손끝. 관절 둘은 Garrett, 나머지는 어림
WIDE = np.array([(1.00, .95, .97, .94, .97, 1.03, .74), (.97, .925, .915, .84, .775, .77, .56), (.98, .93, .915, .84, .76, .765, .56),
                 (.93, .875, .85, .785, .725, .72, .53), (.82, .755, .725, .68, .66, .64, .47)])
DEEP = np.array([(.98, .90, .90, .84, .82, .74, .48), (.94, .84, .815, .72, .65, .60, .45), (.95, .87, .84, .74, .66, .61, .46),
                 (.90, .81, .785, .69, .59, .56, .43), (.80, .715, .70, .61, .555, .52, .39)])
ROLL, CUP = np.radians((48, 2, 0, -2, -5)), np.radians((0, 0, 0, 10, 20))                 # 굽는 면이 가운데로 모이는 각(엄지는 옆으로 돌아선 각) / 손바닥을 오목하게 할 때 넷째, 다섯째 손허리뼈가 숙는 각. 어림
LEAN = np.radians([(0, 0, 0), (0, -2, -3), (0, 0, 0), (0, 1.5, 3), (0, 3, 6)])             # 마디마다 가운뎃손가락 쪽으로 쏠린 각. 어림
# 움직이는 범위(도): 엄지는 (벌림, 앞으로 세움, 굽힘, 굽힘), 손가락은 (엄지 쪽으로 벌림, 손마디, 둘째, 끝). 굽힘은 측정 평균, 젖힘과 벌림은 어림
RANGE = np.array([[(-12, 62), (-6, 58), (-10, 61), (-15, 81)], [(-12, 20), (-25, 87), (0, 106), (-6, 70)], [(-12, 12), (-25, 87), (0, 107), (-6, 70)],
                  [(-18, 10), (-25, 87), (0, 107), (-6, 70)], [(-30, 8), (-25, 87), (0, 104), (-6, 68)]], float)
FORE, FLAT = ((1, 4, 8, 12, 17, 24), (1.60, 1.74, 2.16, 2.74, 3.33, 3.28)), ((0, 4, 8, 12, 17, 24), (1.18, 1.05, .88, .70, .45, .35))       # 손목에서 잰 자리마다 팔뚝의 반지름과, 나란한 두 뼈의 간격(반). 어림
NAIL = 1.42, 1.12, 1.15, 1.10, .88                                                          # 손톱의 길이. 어림
CURL = np.array([0, 12, 25, 40, 60, 85])                                                    # 쥐기 전에 둘째 관절을 미리 굽혀 볼 정도
NEARER = "어깨를 앞으로 내밀거나({}_clav), 허리와 가슴을 숙이거나 틀거나, 물건을 몸에 붙인다"     # 팔이 다 펴졌을 때 푸는 길
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Hand:
    """한 사람의 손. length: 손목 주름에서 가운뎃손가락 끝까지, breadth: 손마디의 너비, thick: 가운뎃손마디의 두께(살집). 셋은 꼭 정한다(cm).
    fingers: 손가락 길이의 배율(하나 또는 검지부터 넷), thumb: 엄지의 크기, bony: 0 통통하다 ~ 1 뼈와 힘줄이 드러난다, taper: 1보다 크면 끝이 가늘다,
    nail: 손톱이 손끝을 넘는 길이(cm)와 모양(0 네모 ~ 1 갸름)"""

    def __init__(s, length=None, breadth=None, thick=None, fingers=1., thumb=1., bony=.5, taper=1., nail=(0., .5)):
        if not (length and breadth and thick):
            raise ValueError("손의 크기를 그 사람에 맞게 정한다(cm): length 손목 주름에서 가운뎃손가락 끝까지, breadth 손마디의 너비, thick 가운뎃손마디의 두께(살집). "
                             "어른의 5~95%는 길이 남 18.0~21.2 여 16.3~19.3, 너비 남 8.0~9.6 여 7.1~8.4이고, 두께는 여 평균 2.8에 대략 2.3~3.8이다. "
                             "예: Hand(length=…, breadth=…, thick=…, bony=0~1, fingers=배율, taper=…)")
        s.k = np.array([breadth, length, thick]) / SIZE
        s.g, s.bony, s.nail = float(np.prod(s.k) ** (1 / 3)), float(bony), nail              # g: 살이 풀리는 폭처럼 크기를 따라가는 것의 배율
        b, (x, _, z), th = 2 * s.bony - 1, s.k, np.r_[thumb, np.ones(4)][:, None]
        J = (1 + abs(b) * np.array([(0, .04, .01, .05, .05, .04, .02), (0, -.11, .075, -.11, .075, -.06, -.04)][b > 0])) * np.array([1, 1, .97, .92, .86, .78, .70]) ** (taper - 1) * th ** .6       # 뼈가 드러난 손은 관절이 굵고 마디 사이가 잘록하다. 통통한 손은 고르게 흐른다
        s.W, s.D, s.root = WIDE * x ** .7 * z ** .3 * J, DEEP * z ** .75 * x ** .25 * J, ROOT * s.k
        s.L = BONE * s.k[1] * np.r_[thumb, np.broadcast_to(fingers, 4)][:, None]
        s.L[:, 2] += .42 * s.g - s.D[:, 6]                                                  # 끝점은 손끝에 든 공의 가운데
        y = np.array([2.5, 6, 10, 12.5])                                                    # 팔뚝이 박히는지 볼 자리와 거기의 두께
        s.sleeve, s.fold = (np.outer(y, (0, -1, 0)), np.interp(y / s.g, *FORE) * (x * z) ** .5 + .2 * s.g), {}
        s.at = [s._probe(f) for f in range(5)]

    def _probe(s, f):
        """닿기를 셈할 손가락 f의 점들: (몇째 마디, 그 마디에서 잰 자리, 바닥 가운데 쪽의 겉면인가, 손가락을 따라간 자리 0~3, 그 점을 둘러싼 살). 살을 붙인 곧은 손가락을 한 번 재어 정한다"""
        P, E = s.chain(f, np.zeros(4))
        m, w = Clay(), np.array([(t, 0, a) for t in np.linspace(.35 if f else 1.1, 2.97, 20 if f else 15) for a in ((-78, -40, 0, 40, 78) if f else (-80, -58, -30, 0, 30, 58, 80))] + [(3, *q) for q in ((35, -50), (35, 0), (35, 50), (70, -50), (70, 0), (70, 50), (90, 0))], float)
        s.digit(m, "f", f, P, E, nail=False)
        far, (t, b, a), j = m.gap(), (w * (1, math.pi / 180, math.pi / 180)).T, np.clip(np.ceil(w[:, 0]) - 1, 0, 2).astype(int)
        v = np.stack([np.cos(b) * np.sin(a), np.sin(b), -np.cos(b) * np.cos(a)], 1)       # 바닥 쪽에서 옆과 손끝 쪽으로 돌아간 방향
        c, r = np.c_[0 * t, (t - j) * s.L[f, j], 0 * t], np.full(len(t), 3. * s.g)
        for _ in range(40):
            r -= far(P[j] + np.einsum("kc,kcx->kx", c + v * r[:, None], E[j])) * .9
        c = c + v * r[:, None]
        k = a == 0                                                                          # 바닥 가운데 줄
        p, q = -c[k & (b == 0), 2], np.abs(c[(a == a.max()) & (b == 0), 0]) / math.sin(a.max())
        ball = np.minimum(p, q) * .96                                                       # 모서리나 가는 막대는 겉면의 점 사이로 빠지므로, 살 속에 든 공으로도 잰다
        s.fold[f] = np.interp((1, 2), t[k & (b == 0)], p)                                   # 접힌 관절의 바닥 쪽에 모이는 살
        o = np.zeros(len(ball))
        c, j, t, near, r = np.vstack([c, np.c_[o, c[k & (b == 0), 1], ball - p]]), np.r_[j, j[k & (b == 0)]], np.r_[t, t[k & (b == 0)]], np.r_[np.abs(a) < .8, o > 0], np.r_[0 * a, ball]
        if f == 0:                                                                          # 엄지 두덩은 손바닥의 살이라 따로 어림한다
            (x, _, z), l, (y, q) = s.k, s.L[0, 0], np.array([(y, q) for y in (.2, .44, .7) for q in (-.9, 0, .9)]).T
            k, o = np.sqrt(1 - ((y - .44) / .5) ** 2) * z, 0 * y
            c, j, t, near, r = np.vstack([np.c_[-.35 * x + 1.1 * k * np.sin(q), l * y, -.72 * z - 1.14 * k * np.cos(q)], c]), np.r_[o.astype(int), j], np.r_[y, t], np.r_[o > 0, near], np.r_[o, r]
        return np.r_[j, 0, 1], c, np.r_[near, False, False], np.r_[t, 1, 2], np.r_[r, 0, 0]

    def on(s, side, who=None):
        """그 사람의 왼손("l")이나 오른손("r"). who: 장면의 인물. 손의 자리와 방향이 정해지면 그 팔이 따라오고 손목의 각도가 뼈대에 들어간다"""
        return Grip(s, side, who)

    def chain(s, f, q, cup=0.):
        """손가락 f의 뼈대. q (…, 4): RANGE의 각도 -> 마디점 (…, 4, 3), 마디 셋의 축 (…, 3, 3, 3): 옆, 뻗는 쪽, 등 쪽"""
        a, *t = np.radians(np.moveaxis(np.asarray(q, float), -1, 0))
        c, i, o, O = np.cos(a), np.sin(a), 0 * a, np.broadcast_to(s.root[f], (*a.shape, 3))
        x, d, z, r = np.stack([c, -i, o], -1), np.stack([i, c, o], -1), np.stack([o, o, o + 1], -1), ROLL[f] + o
        if f == 0:                                                                          # 엄지는 앞으로 설수록 지문이 손가락 쪽으로 돈다(맞섬)
            p, *t = t
            d, z, r, t = np.stack([i * np.cos(p), c * np.cos(p), -np.sin(p)], -1), np.stack([i * np.sin(p), c * np.sin(p), np.cos(p)], -1), r + 1.35 * p, (o, *t)
        c, i = np.cos(r)[..., None], np.sin(r)[..., None]
        e, u = x * c - z * i, z * c + x * i
        if CUP[f] * cup:
            c, i = math.cos(CUP[f] * cup), math.sin(CUP[f] * cup)
            M, C = np.array([(1, 0, 0), (0, c, -i), (0, i, c)]), s.root[f] * (.4, 0, 0) + (0, 2.4 * s.k[1], 0)
            O, e, d, u = C + (O - C) @ M, e @ M, d @ M, u @ M
        P, E = [O], []
        for j in range(3):
            c, i, l = np.cos(t[j])[..., None], np.sin(t[j])[..., None], LEAN[f, j]
            d, u = d * c - u * i, u * c + d * i
            d, e = d * math.cos(l) + e * math.sin(l), e * math.cos(l) - d * math.sin(l)
            P.append(P[-1] + d * s.L[f, j])
            E.append(np.stack([e, d, u], -2))
        return np.stack(P, -2), np.stack(E, -3)

    def skin(s, f, P, E):
        """손가락 f의 겉면 점들 (…, K, 3). 끝의 둘은 관절이 접힌 자리다"""
        j, c = s.at[f][0][:-2], s.at[f][1]
        u = E[..., :2, 2, :] + E[..., 1:, 2, :]
        return np.concatenate([P[..., j, :] + np.einsum("kc,...kcx->...kx", c, E[..., j, :, :]), P[..., 1:3, :] - u * (2 * s.fold[f] / np.maximum((u * u).sum(-1), 1.4))[..., None]], -2)

    # ── 살. m은 손의 자리표에 놓은 흙
    def _wrist(s, m, n, fore, t, r, *more):
        """납작한 손목에서 팔꿈치 쪽(fore)으로 갈수록 둥글어지는 관 둘(노뼈와 자뼈). t: 손목에서 팔꿈치 쪽으로 잰 자리들, r: 거기의 반지름, more: 손 쪽으로 이을 (옆, 앞, 반지름)"""
        g, w, X = s.g, (s.k[0] * s.k[2]) ** .5, unit(np.array([1., 0, 0]) - fore[0] * fore)
        off = np.interp(t, *FLAT) * w
        for h in (1, -1):
            m.tube(n, [*(fore * np.array(t)[:, None] * g + X * h * off[:, None]), *((h * a * w, b * s.k[1], 0) for a, b, _ in more)], [*(np.array(r) * w), *(c * w for *_, c in more)], k=1.6 * g)
        return X

    def arm(s, m, n, fore, long):
        """팔뚝: 손목에서 long(cm)만큼. fore: 팔꿈치 쪽"""
        w, t = (s.k[0] * s.k[2]) ** .5, np.unique(np.clip((1, 2, 4, 8, 12, 17, 24, long / s.g), 1, max(long / s.g, 2)))[::-1]
        X = s._wrist(m, n, fore, t, np.interp(t, *FORE), (1.1, .8, 1.2))
        m.ell(n, fore * 2.3 * s.g - X * 1.45 * w + (0, 0, (.80 + .24 * (2 * s.bony - 1)) * w), np.array((.85, 1.1, .85)) * w, k=s.g)      # 자뼈 머리: 새끼 쪽 손목의 혹

    def palm(s, m, n, P, E, fore=np.array([0, -1., 0]), thumb=True):
        """손목에서 손마디까지: 손등, 손바닥, 엄지 두덩, 물갈퀴. P, E: 다섯 손가락의 뼈대. thumb: 엄지 쪽 살까지"""
        (x, y, z), g, b, bend = s.k, s.g, 2 * s.bony - 1, [P[f][0] - s.root[f] for f in range(5)]
        s._wrist(m, n, fore, (3, 1.2, 0), (1.2, 1.52, 1.60), (1.25, 2.2, 1.40), (1.2, 4.6, 1.0))
        V, put = lambda *p: np.array(p, float) * s.k, lambda pts, r, k, **o: m.tube(n, pts, r, k=k * g, **o)
        # 손허리뼈 넷: 손마디 머리까지. 굽힌 손마디는 솟고, 사이는 살이 메운다
        for f, A, B in ((1, (.60, -.6, .25), (1.95, 4.9, .30)), (2, (.20, -.6, .32), (.66, 5.0, .42)), (3, (-.20, -.6, .30), (-.70, 4.8, .33)), (4, (-.60, -.6, .18), (-1.95, 4.3, .05))):
            a = min(max(-E[f][0, 1, 2], 0), 1)
            A, B, K = V(*A), V(*B) + bend[f] * .5, P[f][0] + (0, .06 * a * y, .06 * a * z)
            put([A, (A + B) / 2 + (0, 0, .12 * z), B, K - V(0, .1, .02)], [.75 * z, .98 * z, (.94 - .06 * b) * z, s.D[f, 0] * (1.03 + .02 * a + .02 * b)], 1. - .25 * b)
            if b > -.3:                                                                     # 힘줄: 편 손등에서 손마디로 뻗는다. 마른 손일수록 드러난다
                h = (0, 0, .15 * g - (.13 * b - .01) * (1 - .6 * a) * g)
                put([V(A[0] / x, 1.2, 1.30) - h, B + (0, 0, (.94 - .06 * b) * z) - h, K + (0, -.5 * y, s.D[f, 0] * .97) - h, K + (0, .2 * y, s.D[f, 0] * .80) - h], .15 * g, .35)
        m.ell(n, V(0, 5.0, -.25), V(3.1, 3.6, 1.12 - .14 * b), p=2.5, k=.7 * g)
        # 새끼 두덩, 손가락 밑 두덩(손가락을 굽히면 반쯤 따라 숙는다)
        put([V(-1.35, .3, -.40), V(-2.05, 3.0, -.60), V(-2.40, 5.3, -.52) + bend[4] * .6], np.array([.95, 1.28, 1.08]) * z, 1.2)
        put([P[f][0] - V(0, .55, 0) - unit(E[f][0, 2] + (0, 0, 1)) * .98 * z for f in (1, 2, 3, 4)], np.array([.68, .76, .75, .68]) * z, .9, flat=((0, 1, 0), 1.9))
        # 물갈퀴: 손가락 사이를 잇는 얇은 살. 가운데가 손목 쪽으로 휜다
        for i, j in ((1, 2), (2, 3), (3, 4)):
            for a, r in ((-.1, .60), (.45, .54), (.90, .42), (1.25, .30)):
                A, B = (P[f][0] + E[f][0, 1] * a * y * (1 if f < 4 else .85) - E[f][0, 2] * (.12 + .10 * a) * z for f in (i, j))
                put([A, (A + B) / 2 - V(0, .16 * np.linalg.norm(A - B), 0), B], r * z, .4)
        if not thumb:
            return
        # 엄지: 손허리뼈와 그 위의 살, 검지 사이의 물갈퀴
        T, (d, u), l, K, C = P[0], E[0][0, 1:], s.L[0, 0], P[1][0], V(1.15, 2., .3)
        put([T[0] - d * .3 * y, T[0] + d * l * .5, T[1]], [1.08 * z, .95 * z, s.D[0, 2] * .94], .9)
        put([V(1.0, .7, -.75), T[1] - u * .30 * z - d * 1.0], np.array([.90, .72]) * z, 1.1)
        _seat(m, T[0], E[0][0]).ell(n, (-.35 * x, l * .44, -.72 * z), (1.10 * z, l * .50, 1.14 * z), k=1.2 * g)
        for a, r, h in ((.30, .90, .20), (.52, .78, .42), (.74, .64, .62), (.92, .50, .76)):
            A, B = T[0] + (T[1] - T[0]) * a, C + (K - C) * h
            put([A, (A + B) / 2 - V(0, .10 * np.linalg.norm(A - B) * a, 0), B], np.array([.74, r, .74]) * z, 1.1)

    def digit(s, m, n, f, P, E, nail=True):
        """손가락 하나: 굵기가 흐르듯 변하는 납작한 관 하나에 관절의 모서리, 바닥 쪽의 살, 손톱을 얹는다"""
        w, t, L, g, th, d, q, r = s.W[f], s.D[f], s.L[f], s.g, f == 0, E[:, 1], [], []
        for j in range(th, 3):                                                              # 마디마다: 뿌리 쪽 관절을 지난 자리, 가운데, 끝 쪽 관절에 닿기 전
            c, a = ((.30 * g / L[j], .52, 1 - .34 * g / L[j]), w[2 * j:2 * j + 3] / 1.15) if j < 2 else ((.30 * g / L[j], .55, 1.), (w[4] * .85, t[5] * .96, t[6]))
            c, a = ((0, .30, .62, c[2]), (w[2 * j] * .66, w[2 * j] * .85, a[1], a[2])) if j == th else (c, a)               # 뿌리는 손마디 속에 든다
            q, r = q + [P[j] + d[j] * L[j] * v for v in c], r + [v * .98 for v in a]
        m.tube(n, q, r, flat=(E[1, 0], 1.15), k=.5 * g)
        for j in (1, 2):                                                                    # 굽힌 관절: 등 쪽에 모가 선다
            i, a = 2 * j, math.acos(np.clip(d[j - 1] @ d[j], -1, 1)) / (math.pi / 2)
            if a > .15:
                _seat(m, P[j], unit(E[j - 1] + E[j])).ell(n, (0, 0, .10 * a * t[i]), (w[i] * .92, t[i] * .85, t[i] * .95), p=2.3, k=.30 * g)
        for j, i, y, h in ((0, 1, .60, .38), (1, 3, .50, .45))[th:]:                        # 마디 사이의 살. 관절에서 접힌 금이 된다
            _seat(m, P[j], E[j]).ell(n, (0, L[j] * y, -(.36 - .04 * j) * t[i]), (w[i] * .90, L[j] * h, t[i] * .74), k=.5 * g)
        _seat(m, P[2], E[2]).ell(n, (0, L[2] * .58, -.18 * t[5]), (w[5], L[2] * .42 + t[6] * .95, t[5] * .92), p=2.2, k=.4 * g)      # 지문
        if not nail:
            return
        # 손톱: 겉면 바로 밑에 휜 판을 묻고, 손톱 모양으로 살을 걷어 드러낸다
        long, end, half, (over, shape) = NAIL[f] * g, L[2] + t[6], w[5] * (.74 if th else .71), s.nail
        far, top, free = m.gap(n), P[2] + d[2] * np.array([end - long - .3 * g, end - long, end - .48 * g])[:, None] + E[2, 2] * 2 * t[5], over > .05
        for _ in range(24):
            top = top - E[2, 2] * far(m.world(top))[:, None] * .9
        base, *top = top
        e, v, u = _axes(top[1] - top[0], E[2, 2])
        r = np.array([1, 1, .96, .84 - .4 * shape]) * half / 1.25
        c = np.array([base - u * .10 * g, top[0] - u * .035 * g, top[1] - u * .004 * g, top[1] + v * (.42 * g - r[3] + over) - u * (.05 if free else .02) * g]) - u * r[:, None]
        m.tube(n + ".nail", c, r, flat=(e, 1.25), k=.01)
        if free:                                                                            # 손끝을 넘은 손톱은 속을 비워 얇은 판으로
            m.tube(n + ".nail", c - u * .10 * g + v * .5 * g * np.array([0, 0, 0, 1])[:, None], r, flat=(e, 1.25), k=.01, cut=True)
        long += g if free else -.05 * g
        _seat(m, top[0], (e, v, u)).ell(n, (0, long / 2, 0), (half, long / 2, .30 * g), p=2.7, k=.04 * g, cut=True)
        m.sprout(n + ".nail", n)


def _axes(d, u):
    """뻗는 쪽 d와 등 쪽 u -> 세 축(옆, 뻗는 쪽, 등 쪽)"""
    d = unit(np.asarray(d, float))
    u = unit(u - (u @ d) * d)
    return np.stack([np.cross(d, u), d, u])


def _seat(m, O, E):
    """O에 놓고 세 축 E(옆, 뻗는 쪽, 등 쪽)로 돌린 자리"""
    q = copy.copy(m)
    q.O, q.R = m.world(O), m.R @ np.asarray(E).T
    return q


def _slope(far, p, h=.02):
    """겉면에서 멀어지는 쪽(단위 벡터)"""
    e = np.vstack([np.eye(3), -np.eye(3)]) * h
    d = far(np.asarray(p, float)[..., None, :] + e)
    return unit(d[..., :3] - d[..., 3:])


def _onto(far, p):
    """점을 가장 가까운 겉면에 앉힌다 -> 자리, 겉면이 보는 쪽"""
    p = np.asarray(p, float)
    for _ in range(12):
        p = p - _slope(far, p) * far(p)[..., None]
    return p, _slope(far, p)


def _spin(v):
    """돌림 벡터들(축 x 라디안) -> 회전 행렬들"""
    a, (x, y, z), o = np.linalg.norm(v, axis=-1)[..., None, None] + 1e-12, np.moveaxis(v, -1, 0), 0 * v[..., 0]
    K = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape, 3)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def _fit(off, x, h, lo, hi, turns=40):
    """어긋남들 off(x 여러 벌)의 제곱합이 작아지는 x(르벤버그-마쿼트) -> x, 남은 합. h: 재는 걸음. 난수를 쓰지 않아 늘 같은 답이 나온다"""
    x, lam = np.clip(x, lo, hi), .1
    r = off(x[None])[0]
    for _ in range(turns):
        J = off(x + np.diag(h)) - r                                                         # 걸음 단위로 재어 각도와 cm의 크기를 맞춘다
        g = J @ r
        J[(x <= lo) & (g > 0) | (x >= hi) & (g < 0)] = 0                                     # 끝에 닿아 더 갈 데가 없는 것은 두고 나머지로 푼다
        M, g = J @ J.T, J @ r
        for _ in range(8):
            y = np.clip(x - np.linalg.solve(M + lam * np.diag(np.diag(M)) + np.eye(len(x)) * 1e-6, g) * h, lo, hi)
            q = off(y[None])[0]
            if q @ q < r @ r:
                break
            lam *= 4
        else:
            break
        done, x, r, lam = r @ r - q @ q < 1e-5, y, q, lam * .3
        if done:
            break
    return x, r @ r


class Grip:
    """한 손의 자세. O: 손목 한가운데(장면 좌표), B: 손의 세 축(열마다 엄지 쪽, 손끝 쪽, 손등 쪽), q (5, 4): 관절 각도(RANGE의 차례), cup: 손바닥을 오목하게 한 정도"""

    def __init__(s, hand, side, who):
        s.hand, s.side, s.who, s.sg = hand, side, who, {"l": 1, "r": -1}[side]
        s.O, s.B, s.fore = np.zeros(3), np.diag([s.sg, 1., 1]), np.array([0, -1., 0])
        s.q, s.cup, s._cup = s._curl(.25), .2, None
        s.m = s.far = s.bar = s.name = s.goal = None
        s.what, s.also, s.press, s.short, s.notes, s.near, s.marks, s._mine, s._face, s._way = (), {}, .08, 0., {}, {}, [], [], np.zeros(3), {}
        if who:
            s._follow()

    ko = property(lambda s: "왼손" if s.side == "l" else "오른손")

    def tag(s, part):
        """그 부분의 이름: "palm", "thumb", "index", "middle", "ring", "little". v.mask(g.tag("index"))처럼 쓴다"""
        return f"{s.name}.{s.side}_{part if isinstance(part, str) else DIGITS[part]}"

    def _curl(s, a):
        """힘을 뺀 손에서 주먹까지: 새끼 쪽일수록 더 굽는다"""
        q = [(0, 0, 0, 0)] + [(w, *(np.array([0, 6, 4]) + np.array([84, 98, 64]) * a * (k + (1 - k) * a))) for w, k in ((3, .82), (0, .95), (-3, 1.02), (-8, 1.05))]
        q[0] = [np.interp(a, (0, .3, 1), v) for v in ((44, 30, 6), (8, 30, 44), (4, 12, 42), (4, 16, 42))]
        return np.clip(q, *np.moveaxis(RANGE, -1, 0))

    @property
    def bones(s):
        """손의 자리표로 본 뼈대: 손가락마다의 마디점 넷, 마디 셋의 축"""
        return tuple(zip(*(s.hand.chain(f, s.q[f], s.cup) for f in range(5))))

    def world(s, p):
        """손의 자리표 -> 장면 좌표"""
        return s.O + np.asarray(p, float) @ s.B.T

    def local(s, p):
        """장면 좌표 -> 손의 자리표"""
        return (np.asarray(p, float) - s.O) @ s.B

    def _basis(s, along, back):
        """손끝 쪽과 손등 쪽 -> 세 축"""
        x, y, z = _axes(along, np.asarray(back, float))
        return np.stack([x * s.sg, y, z], 1)

    # ── 앉힌다
    def place(s, wrist, along, back, elbow=None):
        """손목을 그 자리에 놓는다. along: 손목에서 손마디 쪽, back: 손등이 보는 쪽, elbow: 팔꿈치가 있는(인물이면 향할) 점"""
        s.O, s.B, s.goal = np.asarray(wrist, float), s._basis(along, back), None
        return s._arm(elbow)

    def seat(s, m, what, at, along, lift=0., spot=(0., .5), press=.08, elbow=None):
        """손바닥을 겉면에 앉힌다. what: 흙 m에 있는 이름(들), at: 겉면의 한 점(가까우면 된다. 손등은 그 겉면이 보는 쪽을 향한다), along: 손가락이 뻗는 쪽(장면 좌표), lift: 손바닥이 뜨는 거리(cm).
        spot: 그 점에 올 손바닥의 자리 (새끼 쪽 -1 ~ 엄지 쪽 1, 손목 0 ~ 손가락 뿌리 1), press: 살이 눌리는 깊이. 손목과 팔뚝이 박히면 손을 기울여 뺀다"""
        s._hold(m, what, press)
        p, n = _onto(s.far, at)
        to = np.asarray(along, float) - (np.asarray(along, float) @ n) * n
        if np.linalg.norm(to) < .1 * np.linalg.norm(along):
            raise ValueError(f"along이 겉면에 곧게 선다. 겉면({', '.join(f'{x:.2f}' for x in n)} 쪽을 본다)을 따라가는 쪽을 준다")
        s.q, s._cup = np.array([(46, 4, 4, 4), (4, 6, 6, 4), (0, 6, 6, 4), (-4, 6, 6, 4), (-10, 6, 6, 4)], float), .15             # 엄지를 옆으로 비킨 편 손바닥으로 잰다
        s.goal = p, n, s._basis(to, n), lift, spot, elbow
        s._frame()
        return s._sit()

    def _sit(s):
        """지금 모양의 손바닥을 정한 자리에 앉힌다: 숙임 a(손목이 뜬다)와 기울임 b를 훑어, 박히지 않으면서 고르게 닿는 것을 고른다"""
        (p, n, B, lift, spot, elbow), h, skin, (meat, r) = s.goal, s.hand, s._skin(), s.own.core(s.own.rows)
        c = skin[np.linalg.norm(skin[:, :2] - np.array(spot) * (h.root[1, 0], h.root[2, 1]), axis=1).argmin()]
        a, b = (v.ravel() for v in np.meshgrid(np.arange(-16, 41, 4), np.arange(-16, 17, 4)))
        B = B @ np.stack([_r("x", -i) @ _r("y", j) for i, j in zip(a, b)])
        O, w = p + n * lift - B @ c, .4 + skin[:, 1] / h.root[2, 1]                         # 손가락 뿌리 쪽이 잘 닿아야 손가락이 겉면을 따라간다
        see = lambda far, q: far(O[:, None] + np.einsum("nij,kj->nki", B, q))
        root = [(P[f][0] + E[f][0, 1] * a * h.L[f, 0], h.D[f, i]) for P, E in (s.bones,) for f in (1, 2, 3, 4) for a, i in ((0, 0), (.5, 1), (1, 2))]
        body, thick = np.vstack([meat, h.sleeve[0], *(q for q, _ in root)]), np.r_[r, h.sleeve[1], [d for _, d in root]]
        O0 = O
        for _ in range(8):
            d = see(s.bar, body) - thick                                                    # 비켜 갈 것에 박히면 그만큼 밀려난다
            i, j = d.argmin(1), np.arange(len(O))
            O = O + _slope(s.bar, O + np.einsum("nij,nj->ni", B, body[i])) * np.maximum(-d[j, i], 0)[:, None]
            low = np.minimum(see(s.far, skin).min(1), (see(s.far, meat) - r).min(1))        # 얇은 그릇의 테처럼 겉면의 점 사이로 빠지는 것은 살 속의 공이 잡는다
            O = O + n * (np.maximum(-s.press - low, 0) if lift > 0 else -s.press - low)[:, None]
        slip = (O - O0) - ((O - O0) @ n)[:, None] * n
        cost = (np.minimum(see(s.far, skin), 2) * w).mean(1) * (lift <= 0) + (a / 28) ** 2 + (b / 24) ** 2 + (slip ** 2).sum(1) / 4
        k = len(body) - len(root)
        cost += 20 * (np.maximum(thick - see(s.bar, body), 0).sum(1) + np.maximum(thick[:k] - see(s.far, body[:k]), 0).sum(1))
        i = cost.argmin()
        s.O, s.B = O[i], B[i]
        low = -s.press - s._low()
        s.O = s.O + n * (max(low, 0) if lift > 0 else low)
        return s._arm(elbow)

    def _hold(s, m, what, press):
        """닿을 것을 정한다. 앞서 붙인 제 살은 걷는다"""
        s._clear()
        s.m, s.what, s.press, s.goal = m, tuple(np.atleast_1d(what)), press, None
        s.far, s.bar = s._apart(s.what)
        s._anew()

    def _anew(s):
        """손가락을 모두 새로 굽힌다: 손가락마다 따로 대 둔 것과 적어 둔 말을 잊는다"""
        s.also = {}
        for k in DIGITS:
            s.notes.pop(k, None)

    def _apart(s, what):
        """흙에서 그 이름들까지의 거리와, 비켜 갈 나머지까지의 거리"""
        for n in what:
            if not s.m.pick(n):
                raise ValueError(f"흙에 {n}이 없다. 먼저 빚거나 m.add(sc[이름])으로 세운다. 있는 이름: {', '.join(dict.fromkeys(r[0] for r in s.m.rows)) or '없음'}")
        on, rest = {id(r) for r in s.m.pick(*what)}, copy.copy(s.m)
        rest.rows = [r for r in s.m.rows if id(r) not in on]
        return s.m.gap(*what), rest.gap()

    def _off(s, p):
        """흙에 있는 모든 것까지의 거리"""
        return np.minimum(s.far(p), s.bar(p))

    def _clear(s):
        if s._mine:
            mine = {id(r) for r in s._mine}
            s.m.rows[:], s._mine = [r for r in s.m.rows if id(r) not in mine], []

    def _frame(s):
        """제 손바닥(손가락이 뚫지 않게)과 오목한 정도를 지금 자세에 맞춘다. 굽힌 손가락은 _keep이 하나씩 보탠다"""
        s.cup = float(np.clip(s.q[3:, 1].mean() / 90, 0, 1) * .8 + .1) if s._cup is None else s._cup
        s.own, s.near, bare = Clay(), {}, Clay()
        s.hand.palm(s.own, "palm", *s.bones)
        s.hand.palm(bare, "palm", *s.bones, thumb=False)
        s._palm, s._bare = s.own.gap("palm"), bare.gap()

    def _skin(s, x=np.linspace(-3.6, 4.4, 14), y=np.linspace(.6, 9.2, 14)):
        """손바닥의 겉면 점들(손의 자리표). 바닥 쪽에서 올려 쏘아 찾는다"""
        x, y = (v.ravel() * k for v, k in zip(np.meshgrid(x, y), s.hand.k))
        p = np.c_[x, y, 0 * x - 5 * s.hand.k[2]]
        for _ in range(24):
            p[:, 2] += s._palm(p) * .95
        return p[np.abs(s._palm(p)) < .05]

    def _low(s):
        """손바닥에서 물건에 가장 가까운(깊은) 데까지의 거리. 가는 막대나 모서리도 놓치지 않게 그 둘레를 촘촘히 다시 잰다"""
        p, near = s._skin(), np.linspace(-.6, .6, 9)
        p, (q, r) = p[s.far(s.world(p)).argmin()] / s.hand.k, s.own.core(s.own.rows)
        return float(min(s.far(s.world(s._skin(p[0] + near, p[1] + near))).min(), (s.far(s.world(q)) - r).min()))

    # ── 팔
    def _follow(s):
        """손을 뼈대의 손목에 맞춘다"""
        J = s.who.joints()
        s.O, R = J[s.side + "_wrist"]
        s.B = np.c_[R[:, 2], -R[:, 1], R[:, 0] * s.sg]
        s.fore = unit(s.local(J[s.side + "_elbow"][0]))

    def _arm(s, elbow=None):
        """손목을 팔에 잇는다. 인물이 있으면 팔을 뻗고, 손의 방향을 팔뚝의 돌림과 손목의 굽힘으로 나누어 뼈대에 넣는다. 손은 그렇게 나온 손목을 따른다"""
        f, sd, s.short, shut = s.who, s.side, 0., False                                     # short: 팔이 못 미친 거리
        s.notes.pop("arm", None), s.notes.pop("wrist", None)
        if f is None:
            s.fore = unit(s.local(s.O - s.B[:, 1] * 25 if elbow is None else elbow))
            now = math.degrees(math.asin(np.clip(-s.fore[2], -1, 1))), math.degrees(math.atan2(s.fore[0], -s.fore[1]))
            over = max(abs(x - np.clip(x, *l)) for x, l in zip(now, LIMITS["wrist"]))
            if over > 2:
                s.notes["wrist"] = f"{s.ko}목이 범위를 {over:.0f}도 넘게 꺾였다. 팔꿈치(elbow)를 손이 뻗는 쪽의 반대편 가까이로 옮긴다"
            return s
        J, W = f.joints(), s.O.copy()
        S, Rp, a, b = J[sd + "_shoulder"][0], J[sd + "_clav"][1], np.linalg.norm(f.OFF[sd + "_elbow"]), np.linalg.norm(f.OFF[sd + "_wrist"])
        R, D = np.c_[s.B[:, 2] * s.sg, -s.B[:, 1], s.B[:, 0]], W - S
        d, dv = np.clip(np.linalg.norm(D), abs(a - b) + 1e-3, a + b - 1e-3), unit(D)
        pole = elbow
        if pole is None:                                                                    # 팔꿈치가 돌 수 있는 원에서, 손목과 어깨가 범위 안이고 가장 편한 자리를 찾는다
            v = J["pelvis"][1] @ np.array([.6 * s.sg, -1, -.6])
            v = unit(v - (v @ dv) * dv)
            ca, t = np.clip((a * a + d * d - b * b) / (2 * a * d), -1, 1), np.radians(np.arange(-180, 180, 6))[:, None]
            E = S + a * (ca * dv + math.sqrt(1 - ca * ca) * (v * np.cos(t) + np.cross(dv, v) * np.sin(t)))
            hit, best, free = s._through(E, S, S + dv * d), (1e9, None), 1e9
            for i, e in enumerate(E):
                over, ease = s._bent(S, e, S + dv * d, Rp, R)
                best, free = min(best, (over ** 2 / 50 + ease + 1.2 * (1 - math.cos(t[i, 0])) + hit[i], i, tuple(e), over)), min(free, over)
            pole, shut = best[2], best[3] > free + 3                                        # shut: 관절이 편한 자리를 두고 막히지 않은 데로 비켰다
        f.set(**{sd + "_elbow": (0, 0), sd + "_wrist": (0, 0)}).reach(sd + "_arm", W, pole=pole)
        r, w, t = _split(f.joints()[sd + "_elbow"][1].T @ R, s.sg)
        f.set(**{sd + "_elbow": (f.A[sd + "_elbow"][0], r), sd + "_wrist": (w, t)})
        s._follow()
        off = math.degrees(math.acos(np.clip((np.trace(R.T @ f.joints()[sd + "_wrist"][1]) - 1) / 2, -1, 1)))
        say = lambda v: "(" + ", ".join(f"{x:.2f}" for x in v) + ")"
        if off > 2:
            over = [f"{n} {x - np.clip(x, *l):+.0f}도" for n, x, l in (("팔뚝 돌림", r, LIMITS["elbow"][1]), ("손목 굽힘", w, LIMITS["wrist"][0]), ("손목 옆 꺾임", t, LIMITS["wrist"][1])) if abs(x - np.clip(x, *l)) > .5]
            s.notes["wrist"] = (f"{s.ko}목이 범위를 넘어({', '.join(over)}) 손을 {off:.0f}도 돌려 맞췄다. 손이 뻗는 쪽을 {say(s.B[:, 1])}, 손등을 {say(s.B[:, 2])} 가까이로 고르거나"
                                f"{' 팔꿈치(elbow)를 다른 데로 두거나' if elbow is not None else ''} 몸의 자리와 방향을 바꾼다")
        if np.linalg.norm(s.O - W) > .5:
            s.short, e = float(np.linalg.norm(s.O - W)), f.A[sd + "_elbow"][0]
            why = "팔이 다 접혔다" if e > 145 else "팔꿈치를 둘 자리가 몸통이나 물건에 막혔다" if shut else "어깨나 팔뚝이 그쪽으로 더 돌지 않는다"
            s.notes["arm"] = f"{s.ko}목이 고른 자리에 {s.short:.1f}cm 못 미친다. " + (
                f"팔이 다 펴져서 팔꿈치(elbow)로는 풀리지 않는다. 어깨가 {say(W - s.O)}cm 더 가야 한다: {NEARER.format(sd)}" if e < 5 else
                f"{why}. 손이 뻗는 쪽을 바꾸거나, 허리와 가슴을 틀거나, 물건을 옮긴다")
        return s

    def _through(s, E, S, W):
        """팔꿈치를 E (N, 3)에 두면 팔이 몸통, 다른 팔, 흙에 있는 것을 뚫는 정도"""
        f, o = s.who, "r" if s.side == "l" else "l"
        J, r = f.joints(), .02 * f.b
        P = np.concatenate([E[:, None] + (Q - E)[:, None] * np.array(t)[:, None] for Q, t in ((W, (0, .25, .5, .75, 1)), (S, (.25, .5)))], 1)
        far = [(np.linalg.norm((P - c) @ R / (e + r), axis=-1) - 1) * e.min() for c, R, e in _trunk(f)]
        for a, b in (("shoulder", "elbow"), ("elbow", "wrist")):
            a, b = J[f"{o}_{a}"][0], J[f"{o}_{b}"][0]
            t = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)[..., None]
            far.append(np.linalg.norm(P - a - t * (b - a), axis=-1) - 2 * r)
        hit = (np.maximum(-np.stack(far), 0).max((0, 2)) / 1.5) ** 2                         # 몸의 살은 조금 눌린다
        if s.far:
            y, w, u = np.arange(3, 21, 3.), (s.hand.k[0] * s.hand.k[2]) ** .5, unit(E - W)[:, None]
            X = unit(s.B[:, 0] - (u @ s.B[:, 0])[..., None] * u) * (np.interp(y, *FLAT) * w)[:, None]
            P = W + u * y[:, None] * s.hand.g
            hit = hit + (np.maximum(np.interp(y, *FORE) * w - np.minimum(s._off(P + X), s._off(P - X)), 0).max(1) / .25) ** 2
        return hit

    def _bent(s, S, E, W, Rp, R):
        """팔꿈치를 E에 두면 -> 범위를 넘는 각의 합(도), 불편한 정도"""
        y, o = unit(S - E), unit(W - E)
        c = -(y @ o)
        z = unit(o + c * y)
        Rs = np.stack([np.cross(y, z), y, z], 1)
        r, w, t = _split((Rs @ _r("x", -math.degrees(math.acos(np.clip(c, -1, 1))))).T @ R, s.sg)
        U = Rp.T @ Rs if s.sg > 0 else _M @ Rp.T @ Rs @ _M
        up, to = math.degrees(math.acos(np.clip(U[1, 1], -1, 1))), math.degrees(math.atan2(-U[0, 1], -U[2, 1]))
        k = math.radians(to)
        T = _rot([-math.cos(k), 0., math.sin(k)], up).T @ U
        tw = math.degrees(math.atan2(T[0, 2], T[0, 0]))
        over = max(up - np.interp(to, *SWING_MAX["shoulder"]), 0) + sum(abs(x - np.clip(x, *l)) for x, l in (
            (tw, LIMITS["shoulder"][2]), (r, LIMITS["elbow"][1]), (w, LIMITS["wrist"][0]), (t, LIMITS["wrist"][1])))
        return over, .5 * (w / 60) ** 2 + .5 * ((t + 5) / 20) ** 2 + .25 * (r / 80) ** 2 + .2 * (tw / 80) ** 2

    # ── 굽힌다
    def _walls(s, f, what=None):
        """손가락 f가 닿을 것과 비킬 것: 겉면 점들 -> 물건까지의 거리(눌리는 깊이를 뺀 것), 제 손바닥과 둘레의 다른 것까지, 먼저 굽힌 손가락들까지. what: 물건 대신 닿을 제 손가락들"""
        (t, r), to = s.hand.at[f][3:], s.also.get(f, (0, s.far))[1]
        far = s.own.gap(*what) if what else to and (lambda c: to(s.world(c)))
        rest = [DIGITS[i] for i in s.near if not what or DIGITS[i] not in what]
        mine, palm, k = s.own.gap(*rest) if rest else None, s._palm if f else s._bare, np.flatnonzero(t > 1.3)

        def walls(c, q):
            d = np.full((3, *c.shape[:-1]), 9.)
            if far:
                d[0] = far(c) + s.press
            if s.bar:
                d[1] = s.bar(s.world(c))
            i = np.flatnonzero((f == 0) | (q[:, 1] + q[:, 2] > 115))                        # 많이 굽히기 전에는 손바닥에 닿을 수 없다
            if len(i):
                d[1][np.ix_(i, k)] = np.minimum(d[1][np.ix_(i, k)], palm(c[np.ix_(i, k)]))
            if mine:
                d[2][:, t > .5] = mine(c[:, t > .5])                                        # 뿌리는 본디 맞붙어 있다
            return d - r
        return walls

    def _close(s, f, q, walk, top, walls):
        """열린 자세들 q (N, 4)에서 관절을 차례로 굽힌다. 어느 마디가 닿으면 거기까지의 관절은 멈추고 그다음 관절이 이어 굽는다(감싸 쥐기). walk (N, 3, 4): 차례마다 네 각도가 움직이는 비, top: 굽힐 끝
        가장 가까운 거리만큼만 나아가므로 뚫고 지나가지 않는다"""
        h, q, now, j = s.hand, np.array(q, float), np.zeros(len(q), int), s.hand.at[f][0]
        stuck = np.ones((len(q), len(j)), bool)                                             # 떠날 때 이미 박혀 있던 점은 빠져나올 때까지 막지 않는다
        for _ in range(60):
            on = np.flatnonzero(now < 3)
            if not len(on):
                break
            P, E = h.chain(f, q[on], s.cup)
            c = h.skin(f, P, E)
            far, palm, mine = walls(c, q[on])
            d = np.minimum(np.minimum(far, palm + .04), mine + .04 if f == 0 else 9.)       # 손가락끼리는 나란히 스치므로 엄지만 막힌다
            stuck[on] &= d < .015
            d = np.where(stuck[on], 9., d)
            now[on] = np.maximum(now[on], np.where(d < .015, j + 1, 0).max(1))
            on, P, c, d = (v[now[on] < 3] for v in (on, P, c, d))
            if not len(on):
                break
            w, row = walk[on, now[on]], np.arange(len(on))
            R = np.linalg.norm(c[:, None] - P[:, :3, None], axis=-1) * (j >= np.arange(3)[:, None])
            pace = (np.abs(np.c_[w[:, 0] + w[:, 1], w[:, 2:]])[..., None] * R).sum(1) + (f == 0) * 1.8 * np.abs(w[:, 1:2])          # 점마다 1라디안에 움직이는 거리의 한도
            step = np.degrees(np.where(j >= now[on][:, None], d / np.maximum(pace, 1e-9), 9.).min(1)).clip(.2, 25)
            lead, end = np.abs(w).argmax(1), top[on].copy()
            if f:
                end[:, 3] = np.minimum(end[:, 3], .67 * q[on, 2] + 22)                      # 끝 관절은 혼자서는 많이 굽지 않는다
            room = (end - q[on])[row, lead] / w[row, lead]
            q[on] = np.clip(q[on] + w * np.minimum(step, np.maximum(room, 0))[:, None], *RANGE[f].T)
            now[on[room <= step]] += 1
        return q

    def _bend(s, f, rest, todo=None, tight=1., loose=False, what=None, look=False):
        """손가락 f를 닿을 때까지 굽혀 제 살에 보탠다. 벌림과 미리 굽혀 둔 정도를 달리해 여러 번 쥐어 보고, 마디가 잘 닿고 옆 손가락과 겹치지 않으며 편한 자세 rest에 가까운 것을 고른다.
        todo: 쥐어 볼 것들 (길, 벌림들, 미리 굽힘들), tight: 굽힘을 rest에 맞추는 힘, loose: 닿으려 하지 않고 rest까지만 굽히되 막히면 멈춘다, look: 정하지 않고 미리 굽힌 정도마다의 점수만 돌려준다"""
        h, (j, _, mid, *_), (lo, hi) = s.hand, s.hand.at[f], RANGE[f].T
        rest, walls, last = np.clip(rest, lo, hi), s._walls(f, what), np.array([(0, 0, 1, .6), (0, 0, 0, 1)], float)

        def cast(kind, a, b):
            """시작 자세, 움직이는 비, 끝. 손가락(0)은 벌림 a, 엄지는 앞으로 세운 각 a에서 손가락 쪽으로 오거나(1) 벌린 각 a에서 앞으로 오거나(2) 세운 각은 두고 끝 두 마디만 굽는다(3). b: 미리 굽힌 정도"""
            o, w = 0 * a, np.zeros((len(a), 3, 4))
            w[:, 1:], w[:, 0, int(kind != 1)] = last, -1 if kind == 1 else 1
            if kind == 3:
                w[:, 0] = last[0]
            q = np.stack([(a, o - 20, b, .6 * b), (o + hi[0], a, b, .5 * b), (a, o + lo[1], b, .5 * b), (a, o + s.q[f, 1], b, .5 * b)][kind], 1)
            return q, w, np.tile(rest if loose else np.where(np.arange(4) == (0 if kind == 1 else 9), lo, hi), (len(a), 1))

        def cost(q):
            P, E = h.chain(f, q, s.cup)
            far, palm, mine = walls(h.skin(f, P, E), q)
            v = (.5 + loose) * ((s._ease(f, q, rest) * (1, tight, tight, 1)) ** 2).sum(1) + 40 * sum(np.maximum(-d - e, 0).max(1) for d, e in ((far, .03), (palm, .06), (mine, .08)))
            if not loose:
                for l, a in ((0, .2), (1, .2 if f else .7), (2, 1.))[f == 0:]:              # 옆이나 등으로 스친 것은 닿은 것으로 치지 않는다
                    v += a * np.sqrt(np.clip(far[:, mid & (j == l)].min(1), 0, 1))
            return v + .6 * (1 + E[:, 2, 2] @ s._face) * (f == 0)                           # 엄지는 다른 손가락과 마주 본다
        a, b = np.arange(-9, 10, 4.5), rest[2] + (-14, 0, 14)
        todo = todo or ([(0, rest[0] + a, b)] if loose and f else [(1, rest[1] + a, b), (2, rest[0] + a, b)] if loose else [(0, rest[0] + np.arange(-9, 10, 3), CURL)] if f else
                        [(1, np.linspace(0, 58, 8), (0, 18, 40)), (2, np.linspace(-10, 56, 8), (0, 25))])
        best = (1e9,)
        for k in (1.3, .4, 0):                                                              # 가장 나은 것의 둘레를 두 번 더 촘촘히
            for kind, a, b in todo:
                a, b = (v.ravel() for v in np.meshgrid(np.clip(a, *RANGE[f, int(kind == 1)]), np.clip(b, 0, hi[2])))
                q = s._close(f, *cast(kind, a, b), walls)
                c = cost(q)
                if look:
                    return c.reshape(len(CURL), -1).min(1)
                i = c.argmin()
                if c[i] < best[0]:
                    best = c[i], q[i], kind, a[i], b[i]
            todo = [(best[2], best[3] + np.arange(-1, 2) * k * (1 if f else 3), best[4] + np.arange(-1, 2) * k * 4)]
        s.q[f], s._way[f] = best[1], (best[2], best[3] + np.array([-1.3, 0, 1.3]) * (1 if f else 3), best[4] + np.array([-5, 0, 5]))
        s._keep(f, walls)

    def _ease(s, f, q, rest):
        """편한 자세 rest에서 벗어난 정도(관절마다). 손마디를 굽힐수록 벌어지지 않고, 끝 관절은 둘째 관절을 따라 굽는다"""
        if f == 0:
            return (q - rest) / (22, 20, 30, 35)
        k = 1 - .6 * np.clip(q[:, 1] / 90, 0, 1)
        return np.c_[(q[:, 0] - rest[0] * k) / (8 * k), (q[:, 1] - rest[1]) / 45, (q[:, 2] - rest[2]) / 45, (q[:, 3] - rest[3] - .66 * (q[:, 2] - rest[2])) / 14]

    def _keep(s, f, walls):
        """정한 손가락을 제 살에 보태고, 물건까지의 틈을 적어 둔다"""
        P, E = s.hand.chain(f, s.q[f], s.cup)
        s.near[f] = float(walls(s.hand.skin(f, P[None], E[None]), s.q[f][None])[0].min() - s.press)
        s.hand.digit(s.own, DIGITS[f], f, P, E, nail=False)

    def _loosen(s, held, rest):
        """나머지 손가락은 닿은 옆 손가락을 따라 굽는다"""
        for f in (1, 2, 3, 4, 0):
            if f not in held:
                near = min((i for i in held if i), key=lambda i: abs(i - f), default=None) if f else None
                s._bend(f, rest[f] if near is None else np.r_[rest[f][0], s.q[near][1:] + (rest[f] - rest[near])[1:]], loose=True)

    def wrap(s, only=DIGITS, spread=0., cup=None):
        """손가락을 물건에 닿을 때까지 굽힌다. 감싸면 마디가 차례로 닿고, 손바닥이 떠 있으면 손끝이 닿는다. 닿지 않는 손가락은 옆 손가락을 따라 굽는다.
        only: 닿게 할 손가락들, spread: 손가락을 더 벌리는 각(도), cup: 손바닥을 오목하게 하는 정도 0~1(안 주면 굽힌 만큼)"""
        if s.far is None:
            raise ValueError("먼저 seat이나 tips로 닿을 물건을 알려 준다")
        rest, s._cup = s._curl(.35), cup
        rest[1:, 0] += np.array([1, .1, -.7, -1.6]) * spread
        want = [f for f in (2, 1, 3, 4, 0) if DIGITS[f] in np.atleast_1d(only)]
        s._way = {}
        s._anew()
        for i in range(8):                                                                  # 손바닥의 모양이 굽힌 정도를 따라 바뀌므로 다시 앉혀 가며 맞춘다
            near, cup = s.near, s.cup
            s._frame()
            low = s._low() + s.press if s.goal else 0.
            if i == 7 or i == 5 and (low > -.12 or 0 not in want or near[0] > .12 or s.notes) or i > 2 and abs(min(low, 0) if s.goal and s.goal[3] else low) < .06:
                s.near, s.cup = near, cup
                break
            if i and s.goal:
                s._sit()
            if i == 0 and any(want):                                                        # 네 손가락이 나란하게, 미리 굽혀 두는 정도를 함께 고른다
                b = CURL[sum(s._bend(f, rest[f], look=True) for f in want if f).argmin()]
                s._way = {f: (0, rest[f][0] + np.arange(-9, 10, 3), b + np.array([-10, 0, 10])) for f in want if f}
            for f in want:
                if f == 0:                                                                  # 굽힌 손가락들의 등이 보는 쪽. 손바닥 쪽으로 돌아왔을수록 엄지가 마주 선다
                    e = [s.hand.chain(i, s.q[i], s.cup)[1][2, 2] for i in s.near if s.near[i] < .12]
                    e = unit(np.sum(e, 0)) if e else np.zeros(3)
                    s._face = e * (1 - e[2]) / 2
                n, todo = 2 if f in (1, 3) else 3, [s._way[f]] if f in s._way else None
                if f == 0 and i > 4:                                                        # 맞선 엄지를 따라 두덩이 물건으로 끌려 들어가 끝나지 않을 때: 뿌리는 두고 끝 두 마디로 닿는다
                    s._bend(0, rest[0], [(3, s.q[0, 0] + np.arange(-12, 13, 4), (-10, 10))])
                elif f in (0, 2) or n not in s.near:
                    s._bend(f, rest[f], todo)
                else:                                                                       # 옆 손가락과 나란히 굽는다
                    s._bend(f, np.r_[rest[f][0], (rest[f] + s.q[n] - rest[n])[1:]], todo, 2.)
            held = [f for f in want if s.near[f] < .12 or f == 0 and i > 4]
            s.near = {f: s.near[f] for f in held}                                            # 닿지 않은 것은 걷어 내고 다시 굽힌다
            s.own.rows[:] = [r for r in s.own.rows if r[0] == "palm" or r[0] in [DIGITS[f] for f in held]]
            s._loosen(held, rest)
        return s._rough()

    def tips(s, m, what, points, along=None, back=None, press=.08, elbow=None):
        """손끝의 살을 고른 점에 댄다(집기, 짚기, 누르기, 펜 쥐기). points: {"thumb": 점, "index": 점, …} 겉면의 점(가까우면 된다).
        along: 손목에서 손끝으로 뻗는 쪽(어림이면 된다), back: 손등이 보는 쪽(안 줘도 된다). 손목의 자리는 그 손가락들이 편하게 닿는 데로 스스로 정한다.
        along을 안 주면 지금 앉힌 자리에서 손가락만 움직인다. 나머지 손가락은 따라 굽는다"""
        s._hold(m, what, press)
        use = [DIGITS.index(k) for k in points]
        T, N = (np.array(v) for v in zip(*(_onto(s.far, p) for p in points.values())))
        meet = 0 in use and len(use) > 1 and N[use.index(0)] @ N[[i for i, f in enumerate(use) if f]].mean(0) < 0          # 엄지가 마주 보나, 나란히 짚나
        rest, s._cup, s._face = s._curl(.35), None, np.zeros(3)
        if meet:
            rest[:] = (12, 46, 8, 14), (2, 48, 46, 24), (0, 52, 48, 26), (-3, 56, 50, 28), (-8, 58, 50, 30)
        s.q = rest.copy()
        s._frame()
        if along is not None:
            along, back = unit(np.asarray(along, float)), None if back is None else unit(np.asarray(back, float))
            s._reach(use, T, N, rest, along, back)
            s._frame()                                                                      # 엄지가 움직인 만큼 달라진 살로 한 번 더
            s._reach(use, T, N, rest, along, back, False)
            s._arm(elbow)
        s._frame()
        for f in sorted(use, key=lambda f: (f == 0, f)):
            s._aim(f, rest[f], s.local(T[use.index(f)]), N[use.index(f)] @ s.B)
        s._loosen(use, rest)
        return s._rough()

    def touch(s, what, points):
        """쥐거나 짚은 채로(seat, tips 다음에) 고른 손가락만 흙에 있는 다른 것의 고른 점에 댄다: 자루를 쥔 손의 엄지를 그 앞의 물건에. points는 tips와 같다.
        손목과 나머지 손가락은 그대로고, 검사도 그 손가락은 그것과 견준다"""
        if s.far is None:
            raise ValueError("먼저 seat이나 tips로 닿을 물건을 알려 준다")
        s._clear()
        s._cup, what, use, rest = s.cup, tuple(np.atleast_1d(what)), [DIGITS.index(k) for k in points], s._curl(.35)
        s._frame()
        for f in set(range(5)) - set(use):
            s._keep(f, s._walls(f))
        far, s.bar = s._apart(what)
        for f, p in zip(use, points.values()):
            s.also[f], (T, n) = (what, far), _onto(far, p)
            T, n = s.local(T), n @ s.B
            s._aim(f, rest[f], T, n)
            P, E = s.hand.chain(f, s.q[f][None], s.cup)
            miss = np.linalg.norm(s._touch(f, s.hand.skin(f, P, E), E, T, n)[0, :3]) / 8
            s.notes.pop(DIGITS[f], None)
            if miss > 1:
                s.notes[DIGITS[f]] = f"{s.ko} {KO[f]}: 고른 점에 {miss:.1f}cm 못 미친다. 그 손가락에 가까운 점을 고르거나 손의 자리를 바꾼다"
        s.far, s.bar = s._apart(s.what)
        return s._rough()

    def _touch(s, f, c, E, T, n):
        """손끝의 살이 점 T(겉면이 보는 쪽 n)에 닿는 데 드는 어긋남들: 옮겨 갈 벡터, 옆으로 기운 정도, 손가락이 겉면에 선 정도. c: 겉면 점들"""
        c, n = c[:, (s.hand.at[f][3] > 2.3) & (s.hand.at[f][4] == 0)], np.broadcast_to(n, (len(c), 3))
        h = np.einsum("nki,ni->nk", c, n)
        w = np.exp(-(h - h.min(-1, keepdims=True)) / .03)
        e = T - n * s.press - (c * (w / w.sum(-1, keepdims=True))[..., None]).sum(1)
        return np.c_[e * 8, (E[:, 2, 0] * n).sum(-1) * .8, (-(E[:, 2, 1] * n).sum(-1) - .4) * .5]

    def _aim(s, f, rest, T, n):
        """손목을 그대로 두고 손끝의 살이 점 T에 오게 손가락 f만 푼다(손의 자리표)"""
        h, walls, (lo, hi), rest, t = s.hand, s._walls(f), RANGE[f].T, np.clip(rest, *RANGE[f].T), s.hand.at[f][3]

        def off(q):
            P, E = h.chain(f, q, s.cup)
            c = h.skin(f, P, E)
            far, palm, mine = walls(c, q)
            return np.c_[s._touch(f, c, E, T, n), s._ease(f, q, rest) * .3, 6 * np.minimum(far + .02, 0), 6 * np.minimum(palm - .02, 0), 6 * np.minimum(mine + .05, 0)]
        s.q[f] = min((_fit(off, q, np.full(4, .5), lo, hi) for q in (s.q[f], rest, rest + (0, -15, 15, 10), rest + (0, 15, -15, -10))), key=lambda v: v[1])[0]
        s._keep(f, walls)

    def _reach(s, use, T, N, rest, along, back, first=True):
        """고른 점들에 손끝이 닿으면서 관절이 가장 편한 손목의 자리와 방향을 찾는다. 손바닥과 마디가 물건에 박히지 않게 한다"""
        n, k, g, (meat, r) = len(use), np.array(use), s.hand.g, s.own.core(s.own.rows)
        tip = np.array([(22, 25, 35, 35), (8, 40, 45, 20)], float)[np.minimum(use, 1)]
        meat, r = np.vstack([meat, s.hand.sleeve[0]]), np.r_[r + .2 * g, s.hand.sleeve[1]]                                           # 손바닥의 살(이음에서 부푼 만큼 더한다)과 팔뚝
        balls = [np.flatnonzero((w > 0) & (t < 2.3)) for t, w in (s.hand.at[f][3:] for f in use)]                           # 끝마디까지의 살 속에 든 공
        r = np.r_[r, np.concatenate([s.hand.at[f][4][i] for f, i in zip(use, balls)])]

        def off(x):
            B, q, O = _spin(x[:, :3]) @ s.B, x[:, 6:].reshape(-1, n, 4), x[:, 3:6]
            out, pts = [(B[..., 1] - along) * .7] + ([] if back is None else [(B[..., 2] - back) * .7]), [np.broadcast_to(meat, (len(x), *meat.shape))]
            for i, f in enumerate(use):
                P, E = s.hand.chain(f, q[:, i], s.cup)
                c = s.hand.skin(f, P, E)
                out += [s._touch(f, c, E, np.einsum("nk,nkj->nj", T[i] - O, B), N[i] @ B), (q[:, i] - rest[f]) / tip[i] * .4]
                pts.append(c[:, balls[i]])
            d = s._off(O[:, None] + np.concatenate(pts, 1) @ B.transpose(0, 2, 1)) - r
            return np.concatenate([*out, (2 if first else 8) * np.minimum(d, 0)], 1)                 # 처음에는 무르게 막아 갇히지 않게 한다
        x = np.r_[np.zeros(3), s.O, s.q[k].ravel()]
        if first:                                                                           # 처음 자리: 편한 자세의 손끝들과 지문이 보는 쪽을 고른 점들과 겉면에 맞춘 것
            P, E = s.bones
            a = np.array([P[f][3] for f in use])
            A = np.vstack([a - a.mean(0), [E[f][2, 2] * 1.2 for f in use], [(0, 2., 0)], [(0, 0, 2. * (back is not None))]])
            u, _, v = np.linalg.svd(np.vstack([T - T.mean(0), N * 1.2, [along * 2.], [along * 0 if back is None else back * 2.]]).T @ A)
            s.B = u @ np.diag([1, 1, np.linalg.det(u @ v) * s.sg]) @ v
            v = np.radians(list(itertools.product((-45, -30, -15, 0, 15, 30, 45), (-30, -15, 0, 15, 30)))) @ s.B[:, [0, 1]].T       # 거기서 숙이고 돌려 본 것 가운데 덜 박히는 셋에서 떠난다
            x = np.c_[v, (T - np.einsum("nij,kj->nki", _spin(v) @ s.B, a)).mean(1), np.tile(rest[k].ravel(), (len(v), 1))]
            x = x[(off(x) ** 2).sum(1).argsort(kind="stable")[:3]]
        h, far = np.r_[np.full(3, .01), np.full(3, .02), np.full(4 * n, .5)], np.full(6, 1e3)
        lo, hi = np.r_[-far, RANGE[k, :, 0].ravel()], np.r_[far, RANGE[k, :, 1].ravel()]
        x, _ = min((_fit(off, v, h, lo, hi, 60) for v in np.atleast_2d(x)), key=lambda v: v[1])
        s.B, s.O = _spin(x[:3]) @ s.B, x[3:6]
        s.q[k] = x[6:].reshape(n, 4)

    def bend(s, curl=None, cup=None, **fingers):
        """관절 각도를 직접 준다(도). curl: 손 전체를 0(폄)~1(주먹)로 자연스럽게, 그 위에 손가락마다 index=(손마디, 둘째, 끝)이나 (벌림, 손마디, 둘째, 끝),
        thumb=(벌림, 앞으로 세움, 굽힘, 굽힘). 벌림은 엄지 쪽이 +"""
        s._cup = s.cup if s.far and curl is None and cup is None else cup                            # 쥔 손에서 몇 손가락만 고치면 나머지는 그대로다
        if curl is not None:
            s.q, s._face = s._curl(curl), np.zeros(3)
            rest = s.q.copy()
            s._anew()
            s._frame()
            s._loosen([0] if curl > .7 else [], rest)
            if curl > .7:                                                                   # 주먹의 엄지는 굽힌 검지와 중지의 가운데 마디 위에 얹힌다
                s._bend(0, rest[0], what=("index", "middle"))
        for k, v in fingers.items():
            f = DIGITS.index(k)
            v = np.r_[s.q[f][0], v] if f and len(v) == 3 else np.asarray(v, float)
            s.q[f] = np.clip(v, *RANGE[f].T)
            s.notes.pop(k, None)
            if np.abs(s.q[f] - v).max() > .5:
                s.notes[k] = f"{s.ko} {KO[f]}: 관절 범위를 넘어 {tuple(int(x) for x in s.q[f])}도로 줄였다"
        s._frame()
        for f in range(5) if s.far else ():                                                 # 닿을 것까지의 틈을 바뀐 각도로 다시 잰다
            s._keep(f, s._walls(f))
        return s._rough()

    def _rough(s):
        """뼈대의 거친 손가락도 비슷하게 굽혀 둔다(sc.xy, sc.check가 보는 것)"""
        if s.who:
            s.who.set(**{s.side + "_hand": np.clip(s.q[1:, 1:].sum(1).mean() / 260, 0, 1), s.side + "_thumb": np.clip(s.q[0, 2:].sum() / 110, 0, 1)})
        return s

    # ── 살을 붙인다
    def flesh(s, name, m=None, arm=12., soft=()):
        """흙에 살을 붙인다. name: 팔의 살과 같은 이름을 주면 손목이 매끈하게 이어진다. 손등과 손바닥은 g.tag("palm"), 손가락은 g.tag("index")로 따로 있어 맞닿아도 녹아 붙지 않고,
        칠할 때 v.mask(name)은 모두를 가리킨다. arm: 손목에서 팔꿈치 쪽으로 함께 빚을 길이(cm), soft: 손가락이 누르면 들어가는 것들(남의 팔, 방석)의 이름"""
        s._clear()
        s.m, s.name, h, (P, E) = m or s.m or Clay(), name, s.hand, s.bones
        t, i = copy.copy(s.m), len(s.m.rows)
        t.O, t.R, s._part = s.O, s.B, {}
        for n in np.atleast_1d(soft) if len(soft) else ():
            for f, d in s.near.items():
                if d < .1:
                    t.tube(n, [P[f][1] + (P[f][2] - P[f][1]) * .3, P[f][2], P[f][3]], np.array([h.D[f, 3], h.D[f, 4], h.D[f, 5]]) * .96, k=.6 * h.g, cut=True)

        def add(part, put, *a):
            j = len(s.m.rows)
            put(t, *a)
            s._part[part] = s.m.rows[j:]
        add("팔뚝", h.arm, name, s.fore, arm)
        add("손바닥", h.palm, s.tag("palm"), P, E, s.fore)
        t.sprout(s.tag("palm"), name, s.fore * h.g, 5. * h.g, .8 * h.g)
        for f in range(5):
            add(KO[f], h.digit, s.tag(f), f, P[f], E[f])
            t.sprout(s.tag(f), s.tag("palm"), P[f][int(f == 0)] + E[f][int(f == 0), 1] * .5 * h.g, 2.2 * h.g, .5 * h.g)
        s._mine = s.m.rows[i:]
        return s

    # ── 잰다
    def check(s, sc=None):
        """손과 팔뚝이 물건, 다른 손, 다른 팔, 몸과 겹친 깊이와 푸는 길, 떠 있는 손가락, 범위를 넘은 관절을 말로 알리고 그 목록을 돌려준다.
        팔이 못 미쳤으면 그 까닭과 푸는 길을 맨 앞에 두고, 거기서 따라 나온 어긋남은 한 줄로 묶는다. 인물이 있으면 아직 빚지 않은 팔과 몸은 뼈대의 굵기로 본다. sc: 장면을 주면 다른 사람까지 본다"""
        if not s.name:
            raise ValueError("살을 붙인(flesh) 다음에 잰다")
        t, out, bad, s.marks, others, mine = Clay(), [s.notes[k] for k in sorted(s.notes, key=lambda k: k != "arm") if k != "wrist" or not s.short], [], [], {}, {id(r) for r in s._mine}
        top = lambda n: top(s.m.kin[n]) if n in s.m.kin else n
        for r in s.m.rows:
            if id(r) not in mine and np.isfinite(r[4:7]).all():
                n = top(r[0])
                others.setdefault(n if n != s.name else f"{s.name}(다른 데)", []).append(r)
        t.segs, to = s.m.segs, [s.also.get(f, (s.what,))[0] for f in range(5)]              # to: 손가락마다 닿을 것
        held = {k: {top(w) if top(w) != s.name else f"{s.name}(다른 데)" for w in q} for k, q in zip(KO, to)}
        for n, rows in (*(("@" + k, v) for k, v in s._part.items()), *others.items()):
            t.rows += [[n, *r[1:]] for r in rows if r[1] < 4]                               # 이음매(JOIN)는 덩어리가 아니다

        tell = lambda *q: bad.append(q)                                                     # (무엇이, 겹친 데, 푸는 길)
        move = lambda c: "(" + ", ".join(f"{x:+.1f}" for x in c.away * max(c.deep, .1)) + ")cm"
        bent = s.who.A.get(s.side + "_elbow", (0,))[0] if s.who else 90                     # 팔꿈치를 굽힌 각
        for n in others:
            for part, near in ((KO[f], s.near.get(f, 9)) for f in range(5)) if n == f"{s.name}(다른 데)" else ((k, s.near.get(KO.index(k), 9) if k in KO else 9) for k in s._part):
                c = t.clash("@" + part, n)
                if c.deep > s.press + .1:
                    tell(f"{s.ko} {part}: {n}에 {c.deep:.1f}cm 박혔다", c, f"손을 {move(c)} 옮기거나 " + ("덜 굽힌다" if part in KO else "lift를 키운다" if part == "손바닥" else "팔꿈치(elbow)를 그쪽으로 옮긴다" if bent > 20 else "팔이 거의 다 펴져 팔꿈치로는 풀리지 않으니 " + NEARER.format(s.side)))
                elif n in held.get(part, ()) and c.deep < -.12 and near < .15:
                    tell(f"{s.ko} {part}: {n}에서 {-c.deep:.1f}cm 떠 있다", c, "더 굽히거나 닿을 점을 옮긴다")
        for a, b in itertools.combinations(KO, 2):
            c = t.clash("@" + a, "@" + b)
            if c.deep > s.press + .1:
                tell(f"{s.ko} {a}와 {b}가 {c.deep:.1f}cm 겹쳤다", c, "벌림이나 굽힘을 바꾼다")
        if s.who:
            for f in {id(f): f for f in [s.who, *(sc.figures() if sc else [])]}.values():
                for n, part, b in s._bodies(t, f):
                    c = t.clash("@" + part, n)
                    if c.deep > .8:
                        tell(f"{s.ko[:-1]}{'팔뚝' if part == '뼈팔뚝' else '손'}이 {b}{'과' if (ord(b[-1]) - 0xac00) % 28 else '와'} {c.deep:.1f}cm 겹쳤다", c, f"손을 {move(c)} 옮기거나 팔꿈치(elbow)를 그쪽으로 돌린다")
        due = lambda q: s.short and ("팔뚝" in q[0] or abs(q[1].deep) < 1.3 * s.short + .3)      # 팔이 못 미쳐 따라 나온 것은 한 줄로 묶는다
        if late := [q for q in bad if due(q)]:
            what, c, _ = max(late, key=lambda q: abs(q[1].deep))
            bad = [(f"그래서 {len(late)}군데가 따라 어긋났다. 가장 큰 것은 {what}", c, "팔부터 풀고 다시 잰다")] + [q for q in bad if not due(q)]
        for what, c, fix in bad:
            s.marks.append(c.at)
            out.append(f"[{len(s.marks)}] {what}. {fix}")
        for w in dict.fromkeys([s.what, *to]) if s.what else ():
            say = lambda lo, hi, cm=" {:.1f}cm": ", ".join(KO[f] + cm.format(abs(d)) for f, d in sorted(s.near.items()) if to[f] == w and lo <= d < hi)
            deep = say(-99, -s.press - .1)
            print(f"[손] {s.ko}: {', '.join(w)}에 닿은 손가락은 {say(-s.press - .1, .15, '') or '없다'}. 뜬 손가락은 {say(.15, 99) or '없다'}" + f". 박힌 손가락은 {deep}" * bool(deep))
        print(f"[손] {s.ko}: " + (f"고칠 것 {len(out)}가지" if out else "어긋남 없음"))
        for x in out:
            print(" -", x)
        return out

    def _bodies(s, t, f):
        """그 사람의 팔과 몸을 뼈대의 굵기로 세운다 -> (이름, 견줄 제 부분, 부르는 말)"""
        J, B, me, out = f.joints(), f.b, f is s.who, []
        at, who = lambda j: J[j][0], "" if me else f.name + "의 "
        for sd, ko in (("l", "왼"), ("r", "오른")):
            own = me and sd == s.side
            t.tube("@뼈팔뚝" if own else f"{who}{ko} 팔뚝", [at(sd + "_elbow"), at(sd + "_wrist")], [.021 * B * f.build, .015 * B * f.build])
            t.tube(f"{who}{ko} 위팔", [at(sd + "_shoulder"), at(sd + "_elbow")], [.026 * B * f.build, .021 * B * f.build])
            t.tube(f"{who}{ko} 허벅지", [at(sd + "_hip"), at(sd + "_knee")], [.05 * B * f.build, .034 * B * f.build])
            out += [(f"{who}{ko} 허벅지", k, f"{who}{ko} 허벅지") for k in ("손바닥", "뼈팔뚝")]
            if not own:
                out += [(f"{who}{ko} {x}", k, f"{who}{ko} {x}") for x in ("팔뚝", "위팔") for k in (("뼈팔뚝",) if s.what else ("손바닥", "뼈팔뚝"))]
        for c, R, e in _trunk(f):
            _seat(t, c, R.T).ell(f"{who}몸통", (0, 0, 0), e)
        return out + [(f"{who}몸통", k, f"{who}몸통") for k in ("손바닥", "뼈팔뚝")]

    # ── 손만 크게 본다
    def peek(s, sc=None, path="work/hand.png", size=640, key=(-.5, .8, .6)):
        """손만 크게 본 한 장: 왼쪽은 그림과 같은 카메라로 당겨 본 것(sc를 안 주면 비스듬히 본 것), 오른쪽은 물건을 치운 반대편과 옆.
        초록은 닿은 살, 빨강은 너무 파고든 살, 번호는 check의 번호. 검사도 함께 한다. size: 왼쪽 그림의 크기(크게 하면 또렷하고 느리다), key: 빛이 오는 쪽(장면)"""
        s.check(sc)
        P, (X, Y, Z) = s.world(np.vstack([*s.bones[0], [(0, 0, 0)], [s.fore * 5 * s.hand.g]])), s.B.T
        mid, own, ims = (P.min(0) + P.max(0)) / 2, copy.copy(s.m), []
        own.rows = s.m.pick(s.name)
        far = lambda d, up: Camera(100, 100, mid + unit(d) * 90, mid, 80, up=up)
        d0 = unit(sc.cam.eye - mid) if sc else unit(Z * .7 + X * .6 + Y * .35)
        back = d0 @ Z > 0
        cams = [(sc.cam if sc else far(d0, Y), s.m, size), (far(X * .55 - Z if back else X * .5 + Z + Y * .2, Y), own, size // 2),
                (far(X + Y * .2 + Z * .15 if abs(d0 @ X) < .75 else Y + Z * .4, Y if abs(d0 @ X) < .75 else Z), s.m, size // 2)]
        for cam, m, n in cams:
            p, q, n = cam.project(P), copy.copy(cam), n // 2                                # 반 크기로 보고 늘린다. 손을 화면 가득 보는 것은 느리다
            lo, r = (p.min(0) + p.max(0)) / 2, np.ptp(p, axis=0).max() * .62
            z = n / (2 * r)
            q.F, q.cx, q.cy, q.w, q.h = cam.F * z, (cam.cx - lo[0] + r) * z, (cam.cy - lo[1] + r) * z, float(n), float(n)
            v = m.look(q)
            skin, look = v.mask(s.name), unit(q.eye - mid)
            lit = v.light(key if cam is cams[0][0] and sc else look * .6 + q.u * .6 - q.r * .5, 3, (0, .7, .3), .3).lit ** .45
            im = lit[..., None] * np.where(skin[..., None], (225, 228, 232), (150, 185, 205)) + 255 * (~v.mask())[..., None]
            if s.far:
                d = np.full(skin.shape, 9.)
                d[skin] = np.min([q(v.p[skin]) for q in (s.far, *(a[1] for a in s.also.values()))], 0)
                for on, c in ((np.abs(d) < s.press + .1, (.62, 1., .62)), (d < -s.press - .1, (.45, .45, 1.))):
                    im[on & skin] *= c
            im = np.uint8(np.clip(cv2.GaussianBlur(cv2.resize(np.float32(im), (2 * n, 2 * n), interpolation=cv2.INTER_CUBIC), (0, 0), 1.), 0, 255))
            for i, c in enumerate(s.marks):
                x, y = (int(2 * k) for k in np.nan_to_num(q.project(c)))
                cv2.circle(im, (x, y), 9, (40, 40, 220), 1, cv2.LINE_AA)
                cv2.putText(im, str(i + 1), (x + 10, y + 5), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 220), 1, cv2.LINE_AA)
            ims.append(im)
        out = HERE / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(cv2.imencode(".png", np.hstack([ims[0], np.vstack(ims[1:])[:size]]))[1].tobytes())
        return out

    # ── 칠할 때
    def lines(s, v):
        """보이는 손의 선들. 저마다 kind, finger(DIGITS의 이름), pts(캔버스 좌표), deep(점마다 0~1: 얼마나 깊은 선인가. 폭과 진하기에 곱해 긋는다).
        kind: seam 손가락이 겹치고 맞닿은 선, touch 물건에 닿은 선, crease 편 마디의 등 주름, fold 바닥 쪽 마디의 접힌 금, palm 손금과 손목 주름, nail 손톱의 뿌리와 옆, tip 손끝을 넘은 긴 손톱의 끝"""
        out, (P, E), g = [], s.bones, s.hand.g
        lab, nail, Z = np.zeros(v.id.shape, np.int32), np.zeros(v.id.shape, bool), v.cam.depth(v.p)
        lab[v.mask()] = 7                                                                   # 1~5 손가락, 6 손바닥과 팔, 7 그 밖
        lab[v.mask(s.name)] = 6
        for f in range(5):
            if s.tag(f) in v.names:
                lab[v.mask(s.tag(f))], nail = f + 1, nail | v.mask(s.tag(f) + ".nail")

        def put(kind, f, pts, deep, fade=.18):
            pts, t = np.asarray(pts, float), np.linspace(0, 1, len(pts))
            if len(pts) > 3 and np.hypot(*np.diff(pts, axis=0).T).sum() > .3 * g * v.cam.scale(s.O):                                  # 부스러기는 버린다
                deep = np.broadcast_to(deep, len(pts)) * np.clip(np.minimum(t, 1 - t) / fade, .05, 1)
                k = np.unique(np.linspace(0, len(pts) - 1, min(len(pts), max(len(pts) // 2, 6))).round().astype(int))
                out.append(SimpleNamespace(kind=kind, finger=DIGITS[f] if f < 5 else "palm", pts=pts[k], deep=np.clip(deep, 0, 1)[k]))

        def rims(m):
            """마스크의 바깥선과, 그 점마다 바깥과 안쪽의 자리"""
            if m.sum() < 12:
                return
            D = cv2.GaussianBlur((cv2.distanceTransform(np.uint8(m), cv2.DIST_L2, 5) - cv2.distanceTransform(np.uint8(~m), cv2.DIST_L2, 5)), (0, 0), 1.)
            gy, gx = np.gradient(D)
            for q in merge([m]):
                q = q[(q > 0).all(1) & (q < m.shape[::-1]).all(1)]
                e = unit(np.c_[at(gx, *q.T), at(gy, *q.T)])
                if len(q):
                    yield q, q - e * 1.7, q + e * 1.4

        pix = lambda q: tuple(np.clip(q.astype(int), 0, np.array(lab.shape[::-1]) - 1).T[::-1])

        def runs(on, least=6):
            """이어진 토막들. 닫힌 선이라 끝과 처음이 이어진다"""
            on = cv2.morphologyEx(np.uint8(np.r_[on, on])[None], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0] > 0
            e = np.flatnonzero(np.diff(np.r_[0, np.uint8(on), 0]))
            return [np.arange(a, b) % (len(on) // 2) for a, b in zip(e[::2], e[1::2]) if least <= b - a and a < len(on) // 2 and (a > 0 or not on[len(on) // 2 - 1] or b >= len(on) // 2)]
        for f in range(6):                                                                  # 앞의 것의 바깥선 가운데 뒤에 살이나 물건이 있는 자리
            for q, a, b in rims(lab == f + 1):
                lo, jump, far = at(lab, *a.T), at(Z, *a.T) - at(Z, *b.T), v.p[pix(a)] - v.p[pix(b)]
                torn = np.maximum(np.abs((far * v.n[pix(a)]).sum(1)), np.abs((far * v.n[pix(b)]).sum(1))) > .05 + 6 / v.cam.scale(s.O) ** 2                # 이어진 살에서 이름만 바뀌는 뿌리는 선이 아니다
                body = np.where(lo == 6, torn & (jump > .35), (lo > 0) & (lo < 6) & (lo != f + 1) & (torn & (jump > .1) if f == 5 else (jump > .1) | (jump > -.1) & (f + 1 < lo)))
                snug, by = np.zeros(len(q)), v.id[pix(a)] * (lo == 7) * (f < 5)             # 바로 밖에 보이는 것에 붙은 정도: 닿은 손가락의 바깥선은 거기서 반두께쯤 떠 있고, 옆에서 볼수록 더 붙는다
                for i in np.unique(by[by > 0]):
                    snug[by == i] = 1.6 - s.m.gap(v.names[i - 1])(v.p[pix(b)][by == i]) / s.hand.D[f, 3]
                for kind, on in (("seam", body), ("touch", snug > .1)):
                    for i in runs(on):
                        k = cv2.blur((jump if kind == "seam" else snug)[i].astype(np.float32)[None], (9, 1))[0]
                        p, k = q[i], .5 + .5 * np.clip(k / .8, 0, 1) if kind == "seam" else np.clip(k, 0, 1)
                        if f < 5 and np.linalg.norm(p[0] - v.cam.project(s.world(P[f][0]))) > np.linalg.norm(p[-1] - v.cam.project(s.world(P[f][0]))):
                            p, k, i = p[::-1], k[::-1], i[::-1]                             # 뿌리에서 손끝으로
                        if f and f < 5:                                                     # 손마디 사이의 골에서 물갈퀴까지는 서서히 드러난다
                            w = s.local(v.p[pix(b[i])])
                            k = k * np.clip(((w - P[f][0]) @ E[f][0, 1] / s.hand.L[f, 0] - .05) / .4, .05, 1)
                        put(kind, f, p, k, .1)
            if f < 5 and s.tag(f) in v.names:                                               # 손톱의 테: 뿌리와 양옆. 끝은 손끝을 넘은 긴 손톱에서만
                me = nail & (lab == f + 1)
                for q, a, b in rims(me):
                    w = s.local(v.p[me]) @ E[f][2, :2].T
                    to = unit(np.linalg.lstsq(np.c_[w, 0 * w[:, 0] + 1], np.argwhere(me)[:, ::-1], rcond=None)[0][1])               # 화면에서 손톱이 뻗는 쪽
                    skin, end = (at(lab, *a.T) == f + 1) & ~at(nail, *a.T), unit(a - b) @ to > .35
                    for kind, on in (("nail", skin & ~end), ("tip", end & (s.hand.nail[0] > .05))):
                        for i in runs(on, 4):
                            put(kind, f, q[i], .8 if kind == "nail" else .5)
        # 마디를 감아 도는 주름: 펴면 등에 생기고, 굽히면 등은 펴지고 바닥이 접힌다
        for f in range(5):
            for j, (rows, wide) in ((1, (((-.30, .5), (-.10, .9), (.10, 1.), (.31, .55)), 62)), (2, (((-.09, .8), (.11, .6)), 50))):
                bend = math.degrees(math.acos(np.clip(E[f][j - 1, 1] @ E[f][j, 1], -1, 1)))
                e, d, u = unit(E[f][j - 1] + E[f][j])
                w, h = s.hand.W[f, 2 * j] * 1.03, s.hand.D[f, 2 * j] * 1.05

                def ring(y, a0, a1, bow):
                    a = np.radians(np.linspace(a0, a1, 9))
                    return s.world(P[f][j] + d * (y * g + bow * g * (1 - np.linspace(-1, 1, 9) ** 2))[:, None] + np.outer(np.sin(a), e) * w + np.outer(np.cos(a), u) * h)
                for y, k in rows:
                    for q in v.seen(ring(y, -wide * k, wide * k, .07 * np.sign(y)), s.tag(f)) if bend < 50 else ():
                        put("crease", f, q, k * (1 - bend / 50) * (.45 + .55 * s.hand.bony), .35)
                for y in ((-.1, .12) if j == 1 and f else (0.,)):
                    for q in v.seen(ring(y, 110, 250, -.05), s.tag(f)):
                        put("fold", f, q, .35 + .65 * min(bend / 80, 1), .3)
        c = [np.clip(np.degrees(np.arcsin(np.clip(-E[f][0, 1, 2], -1, 1))) / 70, 0, 1) for f in range(5)]
        for q, k in (([(2.9, 6.5), (1.6, 5.7), (.6, 4.), (.35, 1.6)], c[0]), ([(2.9, 6.8), (1.2, 6.2), (-.8, 5.2), (-2.3, 4.3)], (c[1] + c[2]) / 2),
                     ([(-3.4, 6.1), (-1.7, 6.7), (.2, 7.4), (1.5, 8.3)], (c[3] + c[4]) / 2), ([(-2.4, .1), (0, -.15), (2.4, .1)], max(-s.fore[2], 0))):
            for p in v.seen(s.world(np.c_[np.array(q), np.full(len(q), -1.9)] * s.hand.k), s.name):
                put("palm", 9, p, .35 + .65 * k, .25)
        return out

    def grain(s, v, turn):
        """손과 팔의 결(라디안 지도): 0이면 뼈를 따라, 90이면 감아 돈다. 손가락, 손등, 팔뚝이 저마다 제 뼈를 따른다"""
        on, (P, E) = v.mask(s.name), s.bones
        p, base = s.local(v.p[on]), [P[f][0] * (.42, .15, .3) for f in range(1, 5)]
        seg = [(P[f][j], P[f][j + 1], f) for f in range(5) for j in range(3)] + [(b, P[f + 1][0], 5) for f, b in enumerate(base)] + [(P[0][0], P[0][1], 5), (s.fore * 30, s.fore * .5, 5)]
        lab, d, w = np.full(on.shape, 5), np.zeros((len(p), 3)), np.zeros(len(p))
        for f in range(5):
            if s.tag(f) in v.names:
                lab[v.mask(s.tag(f))] = f
        for a, b, f in seg:
            t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            k = 1 / (((p - a - t[:, None] * (b - a)) ** 2).sum(1) + .02) ** 3 * (lab[on] == f)
            d, w = d + k[:, None] * unit(b - a), w + k
        axis = np.zeros((*on.shape, 3))
        axis[...] = -(s.B @ s.fore)
        axis[on] = (d / np.maximum(w, 1e-30)[:, None]) @ s.B.T
        return v.grain(axis, turn)


def _trunk(f):
    """그 사람의 몸통을 어림한 타원체 셋: 가운데, 축, 반지름"""
    J, B = f.joints(), f.b
    return [(J[j][0] + J[j][1] @ (np.array(c) * B), J[j][1], np.array(r) * B * (f.build, 1, f.build)) for j, c, r in (
        ("chest", (0, .06, 0), (.085 * f.shoulders, .08, .06)), ("waist", (0, .05, .005), (.072, .065, .055)), ("pelvis", (0, -.01, -.005), (.095 * f.hips, .065, .065)))]


def _split(M, sg):
    """팔꿈치에서 본 손목의 회전 -> 팔뚝의 돌림, 손목의 굽힘과 옆 꺾임(도). figure의 elbow, wrist와 같은 뜻"""
    a, c, d = math.atan2(-M[2, 0], M[0, 0]), math.asin(np.clip(M[1, 0], -1, 1)), math.atan2(-M[1, 2], M[1, 1])
    return -sg * math.degrees(a), -sg * math.degrees(c), -math.degrees(d)
