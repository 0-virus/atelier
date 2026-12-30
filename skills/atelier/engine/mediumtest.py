"""재료별 칠하기 점검: 기울기, 원, 띠 같은 추상 지도에 재료마다 겹겹이 칠해, 목표와의 어긋남이 줄고 면 밖으로 새지 않는지 수치로 본다.
빛깔과 방향은 아무렇게나 고른 것이다. 본보기로 삼을 값이 아니다.
python -m mediumtest"""
import sys, time
from hand import *
from medium import _dist, _even, _lab, _rgb

ok = True
w, h = 260, 220
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + .5
disk = lambda x, y, R: np.hypot(xx - x, yy - y) < R
ring = lambda x, y, a, b=None, n=60: np.c_[x + a * np.cos(np.linspace(0, 2 * np.pi, n, endpoint=False)), y + (b or a) * np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False))]


def check(name, cond, detail=""):
    global ok
    print("통과" if cond else "실패!", name, detail)
    ok &= bool(cond)


def blank(r, scale=1.6, surface="paper"):
    return Canvas(w, h, surface, r.uniform(.6, .85, 3), scale=scale)


def off(c, m, goal, ch=3):
    """눈을 가늘게 뜨고 본 화면과 목표의 어긋남(밝기 0~1). ch=1이면 밝기만 본다"""
    a, b = (_lab(_even(z, m.astype(np.float32), 6))[..., :ch] for z in (glance(c), goal))
    return float(np.sqrt(((a - b) ** 2).sum(-1))[m].mean())


def leak(c, before, m, far=2.):
    """면 밖으로 far단위보다 멀리 나간 화소 수를 면의 넓이로 나눈 몫"""
    return float((np.abs(glance(c) - before).max(-1) > .03)[_dist(m) < -far].sum() / max(m.sum(), 1))


def replay(c, *a, **k):
    """기록을 잘게 끊어 다시 칠한 화면이 비트 단위로 같은가"""
    c.flush()
    b = Canvas(*a, **k)
    for rec in c.log:
        if rec[0] == "dry":
            b.dry(rec[1])
            continue
        p = b.prepare(rec)
        cut = [0, p["n"] // 3, p["n"] // 2, p["n"]]
        for i, j in zip(cut, cut[1:]):
            b.run(p, i, j)
    return all(np.array_equal(getattr(b, q), getattr(c, q)) for q in "CHM")


def fills(r):
    """1. 목표까지 채우기: 재료마다, 지도마다"""
    m = disk(130, 110, 70) & ~disk(158, 88, 16)                          # 가운데에 구멍이 있는 원
    maps = dict(원=np.clip(np.hypot(xx - 110, yy - 95) / 95, 0, 1), 띠=.5 + .42 * np.sin(xx / 13 + yy / 40))
    for kind, o in MEDIA.items():
        rows, W = [], np.atleast_1d(o["w"])[-3:]
        one = kind in ("coal", "pencil", "eraser")                       # 한 가지 색으로 칠하는 재료
        for nm, T in maps.items():
            c, ang = blank(r), r.uniform(0, np.pi)
            a, b = r.uniform(.02, .06, 3) * (1 if one else 6), r.uniform(.3, .6, 3)
            T, col = (.1 + .8 * T).astype(np.float32), a if one else None
            if kind == "eraser":                                         # 짙게 칠해 놓고 들어낸다
                c.stroke("gouache", [(0, 110), (260, 110)], 300, a, run=0, streak=0, jit=0)
            paper = _lab(np.float32(c.ground).reshape(1, 1, 3))
            goal = _rgb(paper + (_lab(np.float32(a).reshape(1, 1, 3)) - paper) * T[..., None]) if one else np.float32(a + (b - a) * T[..., None])
            before, ch = glance(c), 1 if one else 3
            idle = lay(c, kind, m, np.float32(kind == "eraser") if one else before, ang, 1., r, col)        # 이미 목표와 같으면
            e, n = [off(c, m, goal, ch)], []
            for k in (*W, W[-1]):                                        # 마지막 겹은 한 번 더 부른다
                n.append(lay(c, kind, m, T if one else goal, ang, 1., r, col, w=k))
                e.append(off(c, m, goal, ch))
            rows.append((all(q < 1.03 * p for p, q in zip(e, e[1:-1])) and e[-1] < .45 * e[0], leak(c, before, m), idle, n[-2:]))
            detail = f"어긋남 {' → '.join(f'{v:.3f}' for v in e)}, 획 {n}"
            if not rows[-1][0]:
                print("   ", nm, detail)
        good, out, idle, more = zip(*rows)
        more = sum(q for _, q in more) / sum(p for p, _ in more)
        check(f"{kind}: 겹마다 목표에 다가간다", all(good), detail)
        check(f"{kind}: 면 밖으로 새지 않는다", max(out) < .006, f"2단위 밖의 화소가 면의 {max(out):.2%}")
        if kind != "eraser":                                             # 고른 진하기로 칠해 가장자리의 자리를 본다
            c, near = blank(r), 60 - np.hypot(xx - 130, yy - 110)
            before = glance(c)
            lay(c, kind, disk(130, 110, 60), np.float32(.7) if one else np.float32(a), ang, 1., r, a if one else None)
            d = np.abs(glance(c) - before).mean(-1)
            out, inn = (float(d[np.abs(near - v) < .4].mean() / d[near > 8].mean()) for v in (-1.5, 1.5))
            check(f"{kind}: 가장자리가 마스크의 경계에 온다", out < .3 and inn > .6, f"경계에서 1.5단위 밖 {out:.2f}, 안 {inn:.2f}")
            if kind == "pencil":                                         # 흑연은 종이의 골까지 묻는다. 하얀 점이 남으면 목탄처럼 거칠다
                v = _lab(c.C[112:240, 144:272])[..., 0]
                rough = float(v.std() / (_lab(before)[..., 0].mean() - v.mean()))
                check("pencil: 종이 알갱이가 남지 않는다", rough < .18, f"진하기에 대한 거칠기 {rough:.2f}")
        check(f"{kind}: 이미 된 자리는 건너뛴다", not any(idle) and more < 1, f"목표와 같으면 {max(idle)}획, 같은 겹을 또 부르면 {more:.0%}")


def focus(r):
    """2. 힘을 모으는 자리"""
    m, left = np.ones((h, w), bool), xx < w / 2
    T, F = (.5 + .35 * np.sin(yy / 6)).astype(np.float32), np.where(left, 0, 1).astype(np.float32)
    for kind in ("oil", "pencil"):
        col = r.uniform(.02, .1, 3)
        goal = dict(col=col) if kind == "pencil" else {}
        G = T if kind == "pencil" else np.float32(col) * (.2 + T[..., None] * 5)
        c = blank(r)
        check(f"{kind}: 힘이 0이면 긋지 않는다", lay(c, kind, m, G, 0., 0., r, **goal) == 0)
        before = glance(c)
        lay(c, kind, m, G, 0., F, r, **goal)
        check(f"{kind}: 힘이 0인 쪽은 그대로다", leak(c, before, ~left) < .004, f"2단위 안쪽의 화소가 {leak(c, before, ~left):.2%}")
        c, W = blank(r), MEDIA[kind]["w"]
        lay(c, kind, m, G, 0., np.where(left, .4, 1).astype(np.float32), r, **goal)
        x, s = (np.array(v) for v in zip(*((np.mean(q[2][:, 0]), q[3]) for q in c.log)))
        thin = s < .7 * W[-2]
        check(f"{kind}: 가는 획은 힘을 모은 쪽에 몰린다", (x[thin] > w / 2 - 6).mean() > .85 and (x < w / 2).sum() > 5, f"{thin.sum()}획 가운데 {(x[thin] > w / 2).mean():.0%}")


def shapes(r):
    """3. 결의 방향, 모양 합치기, 문지르기"""
    c = blank(r)
    near = lambda a, b: np.abs((a - b + np.pi / 2) % np.pi - np.pi / 2)
    arc = np.array([(130 + 80 * math.cos(t), 150 + 80 * math.sin(t)) for t in np.linspace(np.pi, 2 * np.pi, 40)])
    q = arc[4:-4]
    a = at(comb(c, [arc]), *q.T)
    check("결이 길잡이 곡선을 따른다", near(a, np.arctan2(q[:, 1] - 150, q[:, 0] - 130) + np.pi / 2).max() < .1)
    q = ring(130, 110, 60)
    a = at(comb(c, [disk(130, 110, 60)]), *q.T)
    check("결이 면의 가장자리를 따라 돈다", near(a, np.arctan2(q[:, 1] - 110, q[:, 0] - 130) + np.pi / 2).max() < .1)
    m, T = xx < 130, np.where(xx < 130, .3 + yy / h / 2, 0)               # 면 밖의 목표는 비어 있다(0)
    c = blank(r)
    lay(c, "oil", xx < 150, np.float32(extend(T, m)[..., None] * [1, 1, 1]), extend(np.where(m, .5, 9.), m), 1., r)
    a = glance(c).mean(-1)
    check("넓힌 자리가 안쪽 값으로 이어진다", np.array_equal(extend(T, m)[m], T[m]) and np.abs(a[20:200, 132:146] / a[20:200, 112:126] - 1).mean() < .1, f"{np.abs(a[20:200, 132:146] / a[20:200, 112:126] - 1).mean():.3f}")
    size = lambda ps: float(sum(poly(Canvas(w * 4, h * 4, "paper", (1, 1, 1), scale=.25), p * 4).sum() for p in ps)) / 16
    A, B = ring(100, 110, 40), ring(150, 110, 40)
    lens = 2 * 1600 * math.acos(50 / 80) - 50 / 2 * math.sqrt(4 * 1600 - 2500)        # 겹친 넓이
    for nm, ps, want in (("합", merge([A, B]), 3200 * np.pi - lens), ("마스크 합", merge([disk(100, 110, 40), disk(150, 110, 40)]), 3200 * np.pi - lens),
                         ("빼기", merge(A, B), 1600 * np.pi - lens), ("넓히기", merge(A, grow=5), 45 ** 2 * np.pi), ("줄이기", merge(A, grow=-5), 35 ** 2 * np.pi)):
        check(f"모양 {nm}", len(ps) == 1 and abs(size(ps) / want - 1) < .02, f"넓이 {size(ps):.0f}, 식으로 {want:.0f}")
    m = disk(130, 110, 70)
    lay(c, "coal", m, np.float32(.5), .4, 1., r, (.02, .02, .02), w=(20,), rub=0)
    a, before = glance(c), glance(c)
    rub(c, m, .4, r)
    b, inn = glance(c), disk(130, 110, 60)
    check("문지르면 결이 메워지고 진하기는 남는다", b[inn].std() < .85 * a[inn].std() and abs(b[inn].mean() / a[inn].mean() - 1) < .15 and leak(c, before, m) < .006,
          f"거칠기 {a[inn].std():.3f} → {b[inn].std():.3f}")


def flats(r):
    """4. 과슈의 면, 수채와 먹의 물칠"""
    A, hole = ring(130, 110, 80, 60), ring(160, 100, 15)
    c, col = blank(r), r.uniform(.05, .3, 3)
    before = glance(c)
    m = crisp(c, [A], col, r, r.uniform(0, np.pi))
    D, now = _dist(m), glance(c)
    full = np.clip(((now - before) * (col - before)).sum(-1) / ((col - before) ** 2).sum(-1), 0, 1)
    check("과슈: 면이 비지 않고 밖으로 새지 않는다", full[D > 1.5].min() > .65 and full[D > 1.5].mean() > .97 and full[D < -1.5].max() < .1, f"가장 옅은 데 {full[D > 1.5].min():.2f}, 밖 {full[D < -1.5].max():.2f}")
    m = crisp(c, poly(c, A) & ~poly(c, hole), col, r, 0.)
    check("과슈: 구멍은 비운다", not (m & poly(c, ring(160, 100, 12))).any() and m.sum() > 13000)
    c, thin = blank(r, 2.4), []
    for i, R in enumerate((2, 4, 5.5, 6, 7, 8)):
        crisp(c, ring(20 + 40 * i, 30, R), col, r, r.uniform(0, np.pi))
    c.flush()
    Y, X = (np.mgrid[:c.C.shape[0], :c.C.shape[1]] + .5) / c.k
    for i, R in enumerate((2, 4, 5.5, 6, 7, 8)):                          # 화소마다 본다
        q = c.C[np.hypot(X - 20 - 40 * i, Y - 30) < R - 1]
        thin.append(float((((q - c.ground) * (col - c.ground)).sum(-1) / ((col - c.ground) ** 2).sum()).min()))
    check("과슈: 작은 원이 한가운데까지 찬다", min(thin) > .75, f"가장 옅은 데 {min(thin):.2f}")
    m, T, K = disk(130, 110, 95), np.clip((xx - 40) / 180, 0, 1), np.linspace(.05, .8, 4)[:, None] * r.uniform(.6, 1, 3)
    T[_dist(m) < 1.5], c = 0, blank(r)                                    # 윤곽의 잡티와 부스러기
    for x, y in spots(m, 26, r):
        T[disk(x, y, r.uniform(.7, 1.6))] = r.random()
    out = planes(c, m, T, K, (.25, .5, .75), r, r.uniform(0, np.pi))
    now, x = glance(c), np.array([85 - 22.5, 107.5, 152.5, 197.5])
    miss = max(np.abs(now[95:125, int(a) - 6:int(a) + 6].mean((0, 1)) / k - 1).max() for a, k in zip(x, K))
    bits = [cv2.connectedComponents(np.uint8(z))[0] - 1 for q in out for z in (q, m & ~q)]
    line = [float(np.median(xx[110][np.flatnonzero(np.diff(out[i][110].astype(int)))[-1 if i < 2 else 0]])) for i in (0, 1, 3)]
    check("과슈: 명암 면이 문턱에서 나뉘고 제 색이 난다", miss < .06 and np.abs(np.array(line) - (85, 130, 175)).max() < 6, f"색의 어긋남 {miss:.1%}, 경계 {', '.join(f'{v:.0f}' for v in line)}(식으로 85, 130, 175)")
    check("과슈: 부스러기와 윤곽의 잡티를 버린다", max(bits) == 1, f"면마다 조각 {bits}")
    c = blank(r)
    before = glance(c)
    wash(c, A, col, r, load=.8, wet=10, shift=(24, 0), keep=[hole])
    dark = 1 - glance(c).mean(-1) / before.mean(-1)
    D, K = _dist(poly(c, A)), _dist(poly(c, hole))
    check("물칠: 모양 안에만, 남길 자리는 그대로", dark[D < -1.5].max() < .02 and dark[K > 1.5].max() < .02, f"밖 {dark[D < -1.5].max():.3f}, 남긴 자리 {dark[K > 1.5].max():.3f}")
    row = dark[108:113].mean(0)
    step = lambda v: float(np.abs(np.diff(v)).max() / np.ptp(v))         # 1이면 한 단위 안에 뚝 끊긴다
    check("물칠: 민 쪽은 또렷하고 반대쪽은 풀린다", row[53:62].max() < .1 * row.max() and step(row[195:]) > .4 and step(row[45:130]) < .16, f"{step(row[195:]):.2f} / {step(row[45:130]):.2f}")
    c, cut = blank(r), []
    for _ in range(6):                                                    # 칠이 끝나는 자리(바로 옆은 그대로인 화소)의 진하기. 번진 물이 판 끝에서 잘리면 크다
        c.flush()
        a = c.C.copy()
        wash(c, ring(130, 110, 40), col, r, load=.8, wet=25, bloom=0, pool=0, grain=0)
        c.flush()
        v = 1 - (c.C / a).mean(-1)
        cut.append(float(v[(v > 0) & (cv2.erode(v, np.ones((3, 3), np.uint8)) == 0)].max()))
    check("물칠: 크게 번져도 곧은 선으로 잘리지 않는다", max(cut) < .05, f"끝의 진하기 {max(cut):.3f}")
    c = blank(r)
    wash(c, [ring(100, 110, 40), ring(150, 110, 40)], col, r, load=.8, bloom=0, pool=0, grain=0)
    v = glance(c).mean(-1)
    check("물칠: 겹친 모양도 한 겹으로 칠한다", abs(v[105:115, 122:128].mean() / v[105:115, 80:90].mean() - 1) < .03)
    ring_, isle, c = disk(130, 110, 70) & ~disk(130, 110, 45), disk(130, 110, 25), blank(r)
    away = [disk(40, 40, 12), disk(222, 180, 14)]                          # 구멍이 여럿이면 실금이 다른 구멍을 가로지르지 않는다
    before = glance(c)
    wash(c, ~ring_ & ~away[0] & ~away[1], col, r, load=.8, bloom=0)
    dark = 1 - glance(c).mean(-1) / before.mean(-1)
    out, full = max(dark[_dist(k) > 3].max() for k in (ring_, *away)), dark[_dist(isle) > 3].min()
    check("물칠: 구멍은 비우고 구멍 속의 섬은 칠한다", out < .05 and full > .2, f"구멍 {out:.3f}, 섬 {full:.2f}")
    m = crisp(c, isle | ~disk(130, 110, 70), col, r, 0.)
    check("과슈: 구멍 속의 섬도 칠한다", m[110, 130] and m[5, 5] and not m[110, 185])
    c = blank(r)
    before = glance(c)
    wash(c, disk(130, 110, 80) & ~disk(130, 110, 40), col, r, load=.8, wet=8, bloom=0)
    dark = 1 - glance(c).mean(-1) / before.mean(-1)
    far = np.hypot(xx - 130, yy - 110)
    rows = [np.array([dark[np.abs(far - R - t) < .7].mean() for t in range(-16, 17)]) for R in (80, 40)]        # 바깥 가장자리와 구멍의 가장자리를 가로질러 잰 진하기
    soft = [int(((v > .15 * v.max()) & (v < .85 * v.max())).sum()) for v in rows]
    check("물칠: 구멍의 가장자리도 풀린다", min(soft) > 8, f"바깥 {soft[0]}, 구멍 {soft[1]}단위에 걸쳐")


def lines(r):
    """5. 갈필과 힘이 변하는 선"""
    c, col = blank(r, 2.4), r.uniform(.01, .03, 3)
    before = glance(c)
    box = poly(c, [(40, 60), (220, 60), (220, 160), (40, 160)])
    swipe(c, [(30, 110), (130, 110), (230, 110)], 34, col, r, (.8, .3), (0., .7), run=0., mask=box)
    dark = 1 - glance(c).mean(-1) / before.mean(-1)
    up, down = dark[80:105, 70:190], dark[115:140, 70:190]              # 오른쪽으로 나아가는 붓의 왼쪽은 화면의 위다
    a, b = (up, down) if up.mean() > down.mean() else (down, up)
    check("갈필: 한쪽은 짙고 젖고, 다른 쪽은 옅고 마른다", a.mean() > 1.4 * b.mean() and (b < .05).mean() > 2 * (a < .05).mean(), f"진하기 {a.mean():.2f} / {b.mean():.2f}, 빈 자리 {(a < .05).mean():.0%} / {(b < .05).mean():.0%}")
    check("갈필: 왼쪽 가장자리의 값이 왼쪽에 온다", up.mean() > down.mean())
    check("갈필: 마스크 안에만", dark[_dist(box) < -3].max() < .05)
    for tool in ("pencil", "pen", "coal", "aqua"):
        c = blank(r, 2.4, "smooth")
        before = glance(c).mean()
        W, f = [2, 8, 2, 8, 2], [.85, .85, .85, .2, .2]
        swell(c, [(20, 60), (240, 60)], W, f, col, r, tool=tool, amp=0)
        swell(c, [(20, 150), (240, 150)], 4, .5, col, r, tool=tool, amp=0)
        dark = 1 - glance(c).mean(-1) / before
        cols = dark[40:80].sum(0)
        wide, thin = cols[70:80].mean(), cols[125:135].mean()
        check(f"{tool}: 굵기가 변한다", wide > 2.2 * thin, f"폭 8에서 {wide:.1f}, 폭 2에서 {thin:.1f}")
        check(f"{tool}: 진하기가 변한다", wide > 1.8 * cols[180:190].mean())
        v = np.convolve(dark[143:158, 30:230].sum(0), np.ones(5) / 5, "valid")
        if tool != "coal":                                              # 목탄은 종이 결 때문에 본디 고르지 않다
            check(f"{tool}: 고른 선에 점이나 마디가 없다", v.max() < 1.35 * v.mean() and v.min() > .6 * v.mean(), f"가장 진한 데 {v.max() / v.mean():.2f}, 옅은 데 {v.min() / v.mean():.2f}")
        if tool == "aqua":
            wash(c, box, col, r, load=1.5, bloom=0)
            deep = glance(c)
            swell(c, [(30, 110), (230, 120)], [2, 6, 2], [.4, 1, .4], col, r, tool=tool)
            check("aqua: 짙은 담묵 위에서도 밝아지지 않는다", (glance(c) <= deep + 1e-6).all() and (glance(c) < .8 * deep)[box].any())
        c = blank(r, 2.4, "smooth")
        before = glance(c).mean()
        for i, L in enumerate((1, 2, 3, 4, 5, 6)):
            swell(c, [(20 + 40 * i, 60), (20 + 40 * i + L, 60)], [1, 2, 1], .8, col, r, tool=tool)
        short = [(1 - glance(c).mean(-1) / before)[50:70, 10 + 40 * i:36 + 40 * i].sum() for i in range(6)]
        check(f"{tool}: 짧은 선도 긋는다", min(short) > .8 and short[-1] > 1.5 * short[0], f"길이 1에서 {short[0]:.1f}, 6에서 {short[-1]:.1f}")


def edges(r):
    """6. 빈 마스크, 아주 작은 면, 화면 끝과 밖, 재생"""
    key = (w, h, "linen", (.7, .68, .6))
    c, col = Canvas(*key, scale=1.6), (.1, .1, .12)
    tiny = [np.zeros((h, w), bool) for _ in range(6)]
    tiny[1][50, 50], tiny[2][0:3, 0:3], tiny[3][100, 20:60], tiny[4][-2:], tiny[5][:, -30:] = 1, 1, 1, 1, 1
    away = [ring(-200, -200, 40), ring(500, 100, 60), [(10, 10), (10, 10), (10, 10)], [(5, 5), (60, 5)], ring(0, 110, 30), ring(130, 110, 900)]
    n = [lay(c, k, tiny[0], np.float32(.5), 0., 1., r, col) for k in MEDIA] + [rub(c, tiny[0], 0., r), wash(c, tiny[0], col, r), crisp(c, tiny[0], col, r, 0.).sum()]
    check("빈 마스크에는 긋지 않는다", not any(n))
    for k in MEDIA:
        for m in tiny[1:]:
            lay(c, k, m, np.float32(.7), .5, 1., r, col)
    for m in tiny[1:]:
        rub(c, m, .5, r)
        crisp(c, m, col, r, .5)
        planes(c, m, xx / w, [col, (.5, .5, .5)], [.5], r, .5)
        wash(c, m, col, r, wet=3, shift=(2, 1))
        wash(c, ~m, col, r, load=.1, wet=2, keep=[m])
        comb(c, [m])
    for p in away:
        crisp(c, p, col, r, .5)
        wash(c, p, col, r, load=.2, inside=ring(130, 110, 70), keep=away[4])
        merge([p], away[4], 3)
        comb(c, [p])
        swipe(c, p[:9], 6, col, r, (.5, .2), (.2, .6))
        for tool in ("pencil", "aqua"):
            swell(c, p[:9], [1, 3], [.2, .9], col, r, tool=tool)
    c.flush()
    check("작은 면, 화면 끝, 화면 밖에서 죽지 않는다", np.isfinite(c.C).all(), f"{c.n}획")
    check("잘게 끊어 다시 칠해도 같다", replay(c, *key, scale=1.6))
    logs = []
    for _ in range(2):
        r2, c = np.random.default_rng(9), Canvas(*key, scale=1.2)
        for k in MEDIA:
            lay(c, k, disk(130, 110, 60), np.float32(.6), .5, .8, r2, col)
        wash(c, disk(60, 60, 30), col, r2, wet=4)
        swipe(c, [(20, 180), (200, 190)], 9, col, r2, (.7, .2), (.1, .7))
        for tool in ("pencil", "aqua"):
            swell(c, [(20, 20), (90, 40), (200, 20)], [1, 4, 1], [.8, .2], col, r2, tool=tool)
        logs.append([(q[1], q[2].tobytes(), q[3:6], repr(q[6])) for q in c.log])
    check("같은 씨앗이면 같은 획", logs[0] == logs[1], f"{len(logs[0])}획")


def run():
    r = np.random.default_rng(1)
    for f in (fills, focus, shapes, flats, lines, edges):
        f(r)
    return ok


if __name__ == "__main__":
    t = time.time()
    run()
    print(f"{'이상 없음' if ok else '실패가 있다'} ({time.time() - t:.1f}초)")
    sys.exit(0 if ok else 1)
