"""덩어리와 빛 점검: 공, 캡슐, 상자의 자리와 면과 빛을 식으로 푼 값과 견주고, 부풀린 마스크와 주름, 결, 장면의 물건도 본다.
python -m formtest"""
import sys, time
from hand import *
from form import *
from figure import _spine
import form

ok = True


def check(name, cond, detail=""):
    global ok
    print("통과" if cond else "실패!", name, detail)
    ok &= bool(cond)


class Sheet:
    w, h = 320, 240


unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
inner = lambda m, k=2: cv2.erode(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0


def ball_hit(E, eye, c, r):
    """시선 E가 공에 닿는 거리(안 닿으면 nan)"""
    b = (E * (eye - c)).sum(-1)
    with np.errstate(invalid="ignore"):
        return -b - np.sqrt(b * b - ((eye - c) @ (eye - c) - r * r))


def run():
    r = np.random.default_rng(1)                                                    # 빛의 방향과 덩어리는 아무 데나 고른다. 본보기로 삼을 값이 아니다
    sc = Scene(Sheet, eye=(30, 45, 200), look=(0, 10, 0), lens=50, shift=(6, -4))
    cam, eye = sc.cam, sc.cam.eye
    gap = lambda v, q, m: float(np.abs(v.p - q)[m].max())                          # 자리의 가장 큰 어긋남(cm)
    turn = lambda v, n, m: float(np.degrees(np.arccos(np.clip((v.n * n).sum(-1)[m], -1, 1))).max())
    px = 200 / cam.F                                                               # 한 단위가 몇 cm인가
    sun = [unit(d) for d in r.normal(size=(5, 3))]
    key = lambda v, n, m: max(float(np.abs(v.light(d, .5, (0, 0, 0), 0).key - np.clip(n @ d, 0, 1))[m].max()) for d in sun)      # 식으로 푼 면의 밝기와 다른 정도

    # 1. 공, 캡슐, 상자: 어디에 있고 어느 쪽을 보는가
    v = Clay().ell("a", (4, 12, 0), 20).look(sc.cam)
    E = v.ray / np.linalg.norm(v.ray, axis=-1, keepdims=True)
    c = np.array([4., 12, 0])
    t = ball_hit(E, eye, c, 20)
    q = eye + E * np.nan_to_num(t)[..., None]
    m = v.mask("a") & np.isfinite(t)
    rim = lambda v, m: (v.mask("a") != m).sum() / (cv2.dilate(m.astype(np.uint8), np.ones((3, 3))) - m).sum()    # 둘레 화소 가운데 어긋난 몫
    check("공의 윤곽", rim(v, np.isfinite(t)) < .1, f"둘레 화소의 {rim(v, np.isfinite(t)):.1%}만 어긋난다")
    n = (q - c) / 20
    check("공의 자리, 면, 빛", gap(v, q, inner(m)) < .05 and turn(v, n, inner(m)) < 1 and key(v, n, inner(m)) < .02, f"{gap(v, q, inner(m)):.3f}cm, {turn(v, n, inner(m)):.2f}도, {key(v, n, inner(m)):.3f}")
    yy, xx = np.nonzero(m)
    check("화소 자리와 카메라 투영이 같다", np.abs(cam.project(v.p[yy, xx]) - np.c_[xx + .5, yy + .5]).max() < .01)

    a, b, k = np.array([-28., 0, 10]), np.array([25., 22, -14]), 9.
    v, u = Clay().tube("a", [a, b], k).look(sc.cam), unit(b - a)
    oc, L = eye - a, np.linalg.norm(b - a)
    perp = lambda d: d - (d @ u)[..., None] * u
    d, o = perp(E), oc - (oc @ u) * u
    A, B, C = (d * d).sum(-1), (d * o).sum(-1), o @ o - k * k
    with np.errstate(invalid="ignore"):
        t = (-B - np.sqrt(B * B - A * C)) / A
        s = (oc @ u) + t * (E @ u)
        side = np.where((s >= 0) & (s <= L), t, np.nan)
    t = np.nanmin(np.nan_to_num(np.stack([side, ball_hit(E, eye, a, k), ball_hit(E, eye, b, k)]), nan=1e9), 0)
    q = eye + E * np.where(t < 1e8, t, 0)[..., None]
    n = (q - a - np.clip((q - a) @ u, 0, L)[..., None] * u) / k
    m = inner(v.mask("a") & (t < 1e8))
    check("캡슐의 윤곽, 자리, 면, 빛", rim(v, t < 1e8) < .1 and gap(v, q, m) < .05 and turn(v, n, m) < 1.5 and key(v, n, m) < .02, f"{gap(v, q, m):.3f}cm, {turn(v, n, m):.2f}도, {key(v, n, m):.3f}")
    off = 0.
    for n in r.integers(2, 6, 24):                                                  # 굽고 굵기가 변하는 관: 선 위의 촘촘한 공들까지의 거리와 견준다
        q = np.c_[np.cumsum(r.normal(0, 13, (n, 3)), 0), np.sort(r.uniform(2, 8, n))]
        w = cr(q, 300, closed=False) if n > 2 else q[0] + np.linspace(0, 1, 500)[:, None] * (q[1] - q[0])
        w[:, 3] = np.maximum(w[:, 3], q[0, 3])                                      # 고른 굵기보다 가늘어지지 않는다
        Q, V = Clay().tube("a", q[:, :3], q[:, 3]).look(cam).clay
        i, e = r.integers(len(w), size=1500), r.normal(size=(1500, 3))
        P = w[i, :3] + e / np.linalg.norm(e, axis=1)[:, None] * (w[i, 3] * r.uniform(.9, 3, 1500))[:, None]
        d = (np.linalg.norm(P[:, None] - w[:, :3], axis=-1) - w[:, 3]).min(1)
        off = max(off, np.abs(d - [form._dist(*p, Q, V, np.array([0]), 1)[0] for p in P]).max())
    check("굽고 굵기가 변하는 관", off < .15, f"둘레의 점 36000개에서 거리의 차이 {off:.3f}cm")

    v = Clay().box("a", (0, 14, 0), (40, 24, 30), turn=(10, 35, -15)).look(sc.cam)
    R = _spine(10, 35, -15)
    o, d, half = (eye - [0, 14, 0]) @ R, E @ R, np.array([20, 12, 15.])
    t1, t2 = (-half - o) / d, (half - o) / d
    near, far = np.minimum(t1, t2), np.maximum(t1, t2).min(-1)
    t = near.max(-1)
    n = (np.eye(3)[near.argmax(-1)] * -np.sign(d)) @ R.T
    m = v.mask("a") & (t < far)
    edge = inner(m & (cv2.dilate(near.argmax(-1).astype(np.uint8), np.ones((5, 5))) == cv2.erode(near.argmax(-1).astype(np.uint8), np.ones((5, 5)))))
    check("상자의 윤곽, 자리, 면, 빛", rim(v, t < far) < .1 and gap(v, eye + E * t[..., None], edge) < .05 and turn(v, n, edge) < .5 and key(v, n, edge) < .01,
          f"{gap(v, eye + E * t[..., None], edge):.3f}cm, {turn(v, n, edge):.2f}도, {key(v, n, edge):.3f}")

    # 2. 더하고 깎는 순서, 이음, 빈 데
    at = lambda v, p: tuple(np.floor(cam.project(p)[::-1]).astype(int))
    top = unit(eye - [0, 10, 0]) * 20 + [0, 10, 0]                                  # 눈에 가장 가까운 자리
    dep = lambda v: float(np.linalg.norm(v.p[at(v, top)] - eye))
    base = Clay().ell("a", (0, 10, 0), 20)
    whole = dep(base.look(cam))
    cut = dep(Clay().ell("a", (0, 10, 0), 20).ell("a", top, 8, cut=True, k=.1).look(cam))
    first = dep(Clay().ell("a", top, 8, cut=True, k=.1).ell("a", (0, 10, 0), 20).look(cam))
    other = dep(Clay().ell("a", (0, 10, 0), 20).ell("b", top, 8, cut=True, k=.1).look(cam))
    check("깎으면 그만큼 물러난다", abs(cut - whole - 8) < .1, f"{cut - whole:.2f}cm")
    check("깎은 뒤에 붙인 것과 이름이 다른 것은 깎이지 않는다", abs(first - whole) < .02 and abs(other - whole) < .02)
    two = lambda k: Clay().ell("a", (-14, 10, 0), 15, k=k).ell("a", (14, 10, 0), 15, k=k).look(cam)
    soft, hard = two(8), two(0)
    dz = np.linalg.norm(hard.p - eye, axis=-1) - np.linalg.norm(soft.p - eye, axis=-1)
    y, x = at(soft, [0, 10, 5.4])
    m = inner(hard.mask() & soft.mask())
    check("이음은 골만 메우고 먼 데는 그대로다", dz[y, x] > .8 and abs(dz[at(soft, [-24, 14, 5])]) < .02 and dz[m].min() > -.02, f"골이 {dz[y, x]:.2f}cm 찼다")
    v = Clay().ell("a", (0, 10, 0), 12).ell("b", (0, 10, 30), 6).look(cam)
    check("앞의 것이 뒤의 것을 가린다", v.names[v.id[at(v, [0, 10, 36])] - 1] == "b" and v.mask("a").sum() > 100 and not (v.mask("a") & v.mask("b")).any())
    for name, w in (("빈 흙", Clay()), ("화면 밖", Clay().ell("a", (900, 0, 0), 20)), ("눈 뒤", Clay().ell("a", eye * 2, 20)), ("깎기만 한 것", Clay().ell("a", (0, 0, 0), 20, cut=True))):
        v = w.look(cam)
        lit = v.light((1, 1, 1), 30, (0, 1, 0), .3).lit
        check(f"{name}: 아무것도 없다", not v.mask().any() and lit.max() == 0 and np.isfinite(v.grain((0, 1, 0), 90)).all())
    v = Clay().ell("a", (0, 10, 0), 12).tube("a", [(0, 10, 0), (400, 10, -300)], 3).tube("a", [(0, 10, 0), (30, 40, 260)], 2).look(cam)
    check("화면과 눈 뒤로 뻗은 것", v.mask().any() and np.isfinite(v.p).all() and np.isfinite(v.n).all())
    off = miss = 0.
    for _ in range(6):                                                              # 덩어리를 아무렇게나 섞고, 먼 것을 건너뛰지 않고 차례로 셈한 값과 견준다
        m = Clay()
        for i in range(12):
            w, p, o = "ab"[int(r.integers(2))], r.uniform(-20, 20, 3) + [0, 10, 0], dict(k=float(r.choice([.5, 2, 7])), cut=bool(r.random() < .25))
            if i % 3 == 0:
                m.ell(w, p, r.uniform(2, 14, 3), turn=r.uniform(-60, 60, 3), p=float(r.choice([2, 3.5])), **o)
            elif i % 3 == 1:
                m.tube(w, p + r.normal(0, 9, (3, 3)), r.uniform(1, 6, 3), **o)
            else:
                m.box(w, p, r.uniform(4, 16, 3), turn=r.uniform(-60, 60, 3), round=.5, **o)
        v = m.look(cam)
        Q, V = v.clay
        every = np.arange(len(Q))
        miss = max(miss, max(abs(form._dist(*p, Q, V, every, len(Q))[0]) for p in v.p[v.mask()][::9].astype(float)))
        for p in r.uniform(-28, 28, (300, 3)) + [0, 10, 0]:
            best = 1e9
            for w in np.unique(Q[:, 0]):
                d = 1e9
                for i in np.flatnonzero(Q[:, 0] == w):
                    e, k = form._prim(i, Q, V, *(p - Q[i, 4:7]), 1e8), Q[i, 3]
                    d = min(d, e) - max(k - abs(d - e), 0) ** 2 / (4 * k) if Q[i, 2] > 0 else max(d, -e) + max(k - abs(d + e), 0) ** 2 / (4 * k)
                best = min(best, d)
            off = max(off, abs(best - form._dist(*p, Q, V, every, len(Q))[0]))
    check("먼 덩어리를 건너뛰어도 같은 겉면이다", off < 1e-6 and miss < .1, f"거리의 차이 {off:.0e}cm, 겉면에서 {miss:.3f}cm")
    try:
        v.mask("없는 이름")
        check("없는 이름을 알린다", False)
    except ValueError:
        check("없는 이름을 알린다", True)

    # 3. 그림자는 빛줄기가 막힌 자리에 지고, 구석은 어둡다
    v = Clay().box("floor", (0, -1, 0), (900, 2, 900)).ell("a", (0, 24, 0), 14).look(cam)
    P = v.p - np.array([0, 24, 0])
    good = []
    for d in r.uniform(-.5, .5, (4, 3)):
        d = unit(d * [1, 0, 1] + [0, 1, 0])
        L, along = v.light(d, .5, (0, 1, 0), 0), P @ d
        off = np.sqrt(np.maximum((P * P).sum(-1) - along ** 2, 0))                  # 바닥의 점에서 빛 쪽으로 그은 선이 공 가운데를 비켜 간 거리
        fl = v.mask("floor") & (np.abs(off - 14) > 1.5)
        want = (off < 14) & (along < 0)
        good.append(((L.hit > .5) == ~want)[fl].mean() * ((want & fl).sum() > 200))
    check("드리운 그림자의 자리", min(good) > .998, f"{min(good):.2%}")
    W = v.light(d, 40, (0, 1, 0), 0)
    pen = lambda h: ((h > .1) & (h < .9))[v.mask("floor")].sum()
    core = v.mask("floor") & (off < 3) & (along < 0)
    past = np.abs(v.n @ d + .1) < .03                                               # 해라면 막 등진 자리
    check("넓은 광원은 그림자 가장자리가 무르고 등진 데까지 돈다", pen(W.hit) > 4 * pen(L.hit) and W.hit[core].mean() < .25 and W.key[past].min() > .01 > L.key[past].max(),
          f"{pen(L.hit)} -> {pen(W.hit)}화소, 한가운데 {W.hit[core].mean():.2f}, 등진 데 {W.key[past].mean():.2f}")
    mix = v.light(d, .5, (0, 1, 0), .3)
    check("합친 빛 = 주광과 둘레빛의 몫", np.abs(mix.lit - (.7 * mix.key * mix.hit + .3 * mix.amb)).max() < 1e-5 and mix.lit.min() >= 0 and mix.lit.max() <= 1)
    y = v.n[..., 1] * v.mask("a")
    check("둘레빛은 그쪽을 보는 면이 밝다", mix.amb[y > .8].min() > .8 > .3 > mix.amb[y < -.5].max(), f"{mix.amb[y > .8].mean():.2f}, {mix.amb[y < -.5].mean():.2f}")
    v = Clay().box("floor", (0, -1, 0), (900, 2, 900)).box("wall", (0, 100, -40), (900, 200, 2)).ell("a", (0, 60, 10), 9).look(cam)
    y, x = at(v, [30, 0, -39])
    near, far = v.open[y - 3:y + 4, x].min(), v.open[at(v, [30, 0, 30])]
    check("구석은 막히고 트인 데는 트였다", near < .3 and far > .97 and v.open[v.mask("a")].mean() > .97, f"구석 {near:.2f}, 바닥 {far:.2f}")
    m = Clay()
    for i in range(9):                                                              # 납작한 덩어리들. 화면을 8단위 비껴 보아 칸의 경계가 다른 데 오게 한다
        m.ell("ab"[i % 2], r.uniform(-40, 40, 3) + [0, 10, 0], r.permutation([2, *r.uniform(8, 24, 2)]), turn=r.uniform(-60, 60, 3), k=3)
    a, b = (m.look(Scene(Sheet, eye=(30, 45, 200), look=(0, 10, 0), lens=50, shift=(k, k)).cam).light(d, 60, (0, 1, 0), .3).hit for k in (0, 8))
    gap = np.quantile(np.abs(a[:-8, :-8] - b[8:, 8:]), .99)
    check("칸을 어디서 나누든 그림자가 같다", gap < .002, f"차이 {gap:.4f}")
    again = v.light(d, 40, (0, 1, 0), .3)
    check("다시 해도 같다", np.array_equal(again.lit, v.light(d, 40, (0, 1, 0), .3).lit))

    # 4. 자리 옮기기: 인물의 점에 붙이면 자세를 따라간다
    f = sc.figure("f", height=60, at=(0, 0), facing=30).pose("sit").set(neck=(20, 35, 10))
    m = Clay()
    h, J = m.on(f, "head_c"), f.joints()
    check("머리의 왼쪽, 위, 앞", np.allclose(h.world((2, 3, 4)), f.points()["head_c"] + J["head"][1] @ [2, 3, 4]) and np.allclose(h.local(h.world((2, 3, 4))), (2, 3, 4)))
    check("팔다리는 관절에서 -y로 뻗는다", np.allclose(m.on(f, "l_elbow").world((0, -np.linalg.norm(f.OFF["l_wrist"]), 0)), J["l_wrist"][0]) and
          np.allclose(m.on(f, "r_palm").R, J["r_wrist"][1]) and np.allclose(m.on(f, "l_toe").R, J["l_ankle"][1]))
    k = h.on((1, 0, 0), (0, 90, 0))
    check("자리를 거듭 옮긴다", np.allclose(k.world((0, 0, 1)), h.world((2, 0, 0))) and k.rows is m.rows)
    fr = Scene(Sheet, eye=(0, 20, 200), look=(0, 20, 0), lens=50).cam
    v = Clay().ell("a", (18, 25, 3), (5, 9, 3), turn=(10, 20, 30), both=True).tube("a", [(5, 0, 0), (12, 6, 4), (9, 14, 0)], [3, 2, 1], both=True).look(fr)
    check("좌우에 함께 붙이면 거울상", (v.mask() != v.mask()[:, ::-1]).sum() < 5 and np.abs(v.n - v.n[:, ::-1] * [-1, 1, 1])[inner(v.mask())].mean() < .002)

    # 5. 장면의 물건: 엔진이 그린 실루엣과 같고, 그릇은 속이 보인다
    big = Scene(None, 640, 480, eye=(60, 120, 260), look=(0, 45, 0), lens=45)
    for it in (table((-30, 0, 0), (60, 40), 50, turn=20), bowl((45, 40, 0), d=36, h=18), bottle((30, 0, 40), 14, 38), umbrella((5, 60, -30), d=70, shaft=60, tilt=25, toward=40)):
        big.add(it)
        a, b = Clay().add(it).look(big.cam).mask(it.name), big.mask([it.name])
        check(f"{it.name}의 실루엣", (a & b).sum() / (a | b).sum() > .95, f"{(a & b).sum() / (a | b).sum():.3f}")
    v = Clay().add(big["bowl"]).look(big.cam)
    x, y = np.floor(big.cam.project([45, 58, 0])).astype(int)
    check("위에서 보면 그릇의 속이 보인다", v.p[y, x, 1] < 56 and v.p[y, x, 2] < -4 and v.n[y, x, 2] > .5, f"입구 가운데를 보면 {-v.p[y, x, 2]:.0f}cm 뒤, {58 - v.p[y, x, 1]:.0f}cm 아래의 안벽")

    # 6. 가벼운 길: 부풀린 마스크
    yy, xx = np.mgrid[0:240, 0:320] + .5
    strip = (np.abs(xx - 160) < 30)
    v = View(Sheet).dome("a", strip, 100)
    want = np.clip((xx - 160) / 30, -1, 1)
    check("띠는 원기둥처럼 부푼다", np.abs(v.n[..., 0] - want)[np.abs(xx - 160) < 28].max() < .06 and np.abs(v.n[..., 1]).max() < .02,
          f"{np.abs(v.n[..., 0] - want)[np.abs(xx - 160) < 28].max():.3f}")
    v = View(Sheet).dome("a", np.hypot(xx - 160, yy - 120) < 100, 12)
    check("넓은 면은 가장자리만 둥글다", v.n[120, 160, 2] > .999 and v.n[120, 256, 0] > .5)
    s3, s2 = Clay().ell("a", (0, 0, 0), 60).look(View(Sheet).cam), View(Sheet).dome("a", np.hypot(xx - 160, yy - 120) < 60, 200)
    same = all(getattr(s3, k).shape == getattr(s2, k).shape and getattr(s3, k).dtype == getattr(s2, k).dtype for k in ("id", "n", "p", "open", "h"))
    m = np.hypot(xx - 160, yy - 120) < 50
    like, to = [], []
    for d in r.uniform(-1, 1, (5, 3)):
        d[2] = .6                                                                   # 보는 이 쪽에서 비춘다
        a, b = (w.light(d, .5, (0, 0, 0), .2).lit[m] for w in (s3, s2))
        like.append(np.corrcoef(a, b)[0, 1])
        to.append(unit([b @ (xx - 160)[m], b @ (120 - yy)[m]]) @ unit(d[:2]))       # 밝은 데의 무게중심이 빛 쪽에 있다
    check("빚은 공과 부풀린 원은 형식이 같고 빛도 비슷하다", same and np.abs(s3.p - s2.p)[m][:, :2].max() < .05 and min(like) > .97, f"상관 {min(like):.3f}")
    check("부풀린 면은 빛 쪽이 밝다", min(to) > .99, f"방향의 일치 {min(to):.3f}")
    u8 = View(Sheet).dome("a", strip * np.uint8(255), 100).fold(strip * np.uint8(255), [(160, 60), (160, 180)], 8, .5)
    check("0과 255로 된 마스크도 같다", np.array_equal(u8.n, View(Sheet).dome("a", strip, 100).fold("a", [(160, 60), (160, 180)], 8, .5).n))
    dot = np.zeros((240, 320), bool)
    dot[5, 5] = True
    v = View(Sheet).dome("none", dot & False, 9).dome("dot", dot, 9).dome("all", ~dot, 40).dome("flat", strip, 0)
    check("한 점, 화면 전체, 두께 없는 면", v.names == ["dot", "all", "flat"] and np.isfinite(v.n).all() and v.n[120, 160, 2] > .999)

    # 7. 주름
    v = View(Sheet).dome("a", np.ones((240, 320), bool), 20).fold("a", [(160, 40), (160, 200)], 10, .6)
    side = lambda v: v.light((1, 0, .8), .5, (0, 0, 0), .2).lit[120, [152, 168, 60]]
    a, b, flat = side(v)
    check("솟은 주름은 빛 쪽이 밝고 뒤쪽이 어둡다", b > flat + .1 and a < flat - .1, f"{b:.2f} > {flat:.2f} > {a:.2f}")
    v = View(Sheet).dome("a", np.ones((240, 320), bool), 20).fold("a", [(160, 40), (160, 200)], 10, -.9)
    a, b, flat = side(v)
    amb = v.light((0, 0, 1), 60, (0, 0, 0), 1).lit
    check("팬 주름은 거꾸로이고 골이 어둡다", a > b + .2 and amb[120, 160] < amb[120, 60] - .08, f"{a:.2f} > {b:.2f}, 골 {amb[120, 160]:.2f}")
    v = View(Sheet).dome("a", np.ones((240, 320), bool), 20).fold("a", [(160, 40), (160, 200)], 14, .6, lean=.6)
    check("쏠린 쪽(진행 방향의 오른쪽)이 가파르다", np.abs(v.n[120, 130:160, 0]).max() > 1.5 * np.abs(v.n[120, 161:195, 0]).max())
    v = View(Sheet).dome("a", strip, 20).dome("b", xx > 200, 20)
    n0 = v.n.copy()
    v.fold("a", [(100, 100), (300, 140)], [6, 12], [.2, 1, .4]).fold("b", [(900, 900)], 9, 1).fold("b", [(250, 60)], 8, .5)
    check("주름은 그 이름 안에만 잡힌다", np.array_equal(v.n[~strip & (yy > 90)], n0[~strip & (yy > 90)]) and not np.array_equal(v.n[strip], n0[strip]))
    v = Clay().tube("a", [(-40, 30, 10), (0, 5, 20), (35, -20, 5)], [8, 6, 9]).look(View(Sheet).cam)
    m, bits, L = v.mask("a"), [], ((-.5, .8, .4), 3, (0, 1, 0), .3)
    for d in sun:                                                                   # 문턱으로 자른 어두운 면에 1~3화소짜리 점이 몇 개나 생기나
        lit = v.light(d * [1, 1, np.sign(d[2])], 1.5, (0, 1, 0), .3).lit
        bits += [(cv2.connectedComponentsWithStats(np.uint8(m & (lit < t)))[2][1:, 4] <= 3).sum() for t in np.arange(.1, .7, .06)]
    check("윤곽에 어두운 점이 맺히지 않는다", np.mean(bits) < 1.5, f"문턱마다 평균 {np.mean(bits):.1f}개")
    a, cloth = v.light(*L).lit, np.abs(xx - 160) + np.abs(yy - 120) < 130
    b, c = v.dome("b", cloth, 30, behind=["a"]).light(*L), View(Sheet).dome("b", cloth, 30)
    hem, gap = (cv2.dilate(np.uint8(m), np.ones((13, 13))) > 0) & v.mask("b"), np.abs(a - b.lit)[inner(m)].max()
    check("앞에 둔 것은 그대로이고, 뒤의 천은 그 밑으로 이어지며 그림자를 받는다", np.array_equal(v.mask("a"), m) and gap < .02 and np.array_equal(v.n[~m], c.n[~m]) and
          b.hit[hem].min() < .1 and c.light(*L).hit[hem].min() > .9, f"앞의 것의 밝기 차이 {gap:.3f}")
    arm = np.zeros((240, 320), bool)
    arm[100:130] = True
    v = View(Sheet).dome("a", np.ones((240, 320), bool), 20).dome("arm", arm, 30)
    hit = v.light((0, 1, .5), .5, (0, 1, 0), .2).hit[:, 160]
    check("얹은 것이 아래에 그림자를 드리운다", hit[133] < .2 and hit[90] > .95 and hit[200] > .95, f"{hit[133]:.2f}, {hit[90]:.2f}")
    v = View(Sheet).dome("a", np.abs(xx - 160) < 90, 100)
    h, bar = v.h.copy(), (np.abs(yy - 120) < 18) & (np.abs(xx - 160) < 130)
    amb = v.dome("bar", bar, 40).light((0, 0, 1), .5, (0, 0, 0), 1).amb
    check("둥근 것 위에 얹어도 묻히지 않는다", (v.h - h)[bar].min() >= 0 and amb[bar].min() > .5 and amb[140, 160] < .6 < .9 < amb[200, 160], f"얹은 것 {amb[bar].min():.2f}, 바로 아래 {amb[140, 160]:.2f}, 먼 데 {amb[200, 160]:.2f}")

    m, off = Clay().box("floor", (0, -10, 0), (900, 2, 900)).ell("a", (0, 20, 0), 26), 0.
    for d in ((1, 1, 0), (-1, .8, -.6), (.3, 1, -1), (-1, .7, .5)):                 # 옆, 뒤, 앞에서 오는 빛
        a, b, c = (v.light(d, 5, (0, 1, 0), 0).hit for v in (m.look(cam), m.look(cam).fold("a", [(150, 66), (180, 90)], 6, .8), m.look(cam).dome("b", np.hypot(xx - 165, yy - 78) < 6, 4)))
        off = max(off, *(np.abs(a - q)[np.hypot(xx - 165, yy - 78) > 50].max() for q in (b, c)))
    v = View(Sheet).dome("a", np.hypot(xx - 160, yy - 120) < 60, 200).light((1, .4, -.6), 5, (0, 1, 0), 0)
    check("솟은 데는 그 언저리에만 그림자를 준다", off < .01 and v.hit[v.key > .1].min() > .9, f"빚은 면의 먼 데 {off:.3f}, 뒤에서 온 빛을 받는 테두리 {v.hit[v.key > .1].min():.2f}")
    a, b = (v.fold("a", [(160, 40), (160, 200)], 10, .8).light((1, 0, .4), 2, (0, 1, 0), 0).hit for v in (
        Clay().box("a", (0, 0, 0), (900, 900, 9)).look(View(Sheet).cam), View(Sheet).dome("a", np.ones((240, 320), bool), 20)))
    check("주름의 그림자는 빚은 벽에서나 부풀린 판에서나 같다", np.abs(a - b).max() < .05 and a[120, 145] < .1 and a[120, 60] > .95, f"차이 {np.abs(a - b).max():.3f}")

    # 8. 결의 방향과 겉면 위의 선
    near = lambda a, b: np.abs((a - b + np.pi / 2) % np.pi - np.pi / 2)             # 선끼리의 각도 차
    m = Clay().tube("a", [(10, -90, 0), (10, 99, 0)], 12)
    v = m.look(cam)
    y, x = np.nonzero(inner(v.mask(), 3))
    P = v.p[y, x].astype(float)
    n = v.n[y, x].astype(float)
    worst = []
    for deg, T in ((0, [0, 1, 0]), (90, np.cross(n, [0, 1, 0])), (45, np.cross(n, [0, 1, 0]) + [0, 1, 0])):
        q = cam.project(P + np.asarray(T) * .01) - cam.project(P - np.asarray(T) * .01)
        k = np.hypot(*q.T) > .3 * .02 / px
        worst.append(near(v.grain((0, 1, 0), deg)[y, x], np.arctan2(q[:, 1], q[:, 0]))[k].max())
    check("축을 따라, 감아, 비스듬히 도는 결", max(worst) < .02, f"{np.degrees(max(worst)):.2f}도")
    d = View(Sheet).dome("a", strip, 100)
    check("부풀린 면의 결", max(near(d.grain((0, 1, 0), 0), np.pi / 2)[inner(strip)].max(), near(d.grain((0, 1, 0), 90), 0)[inner(strip)].max()) < .02)
    g = v.grain(v.p - np.array([10, 20, 12.]), 0)
    y, x = at(v, [16, 26, 10.4])
    o = cam.project([10, 20, 12])
    check("한 점에서 퍼지는 결", near(g[y, x], math.atan2(y + .5 - o[1], x + .5 - o[0])) < .15)
    a = np.linspace(0, 2 * np.pi, 40)
    ring = np.c_[10 + 20 * np.cos(a), np.full(40, 15.), 20 * np.sin(a)]
    s = m.look(cam).seen(ring)
    total = sum(len(q) for q in s)
    back = Clay().tube("a", [(10, -90, 0), (10, 99, 0)], 12).box("b", (10, 15, 40), (60, 20, 2)).look(cam).seen(ring)
    end = np.ptp(np.vstack(s)[:, 0])
    two = Clay().tube("a", [(10, -90, 0), (10, 99, 0)], 12).box("b", (32, 15, 4), (18, 90, 18)).look(cam)
    q, k = np.array([(x, 15, 18) for x in range(8, 40, 2)]), lambda *n: [bool(two.mask("a")[int(y), int(x)]) for p in two.seen(q, *n) for x, y in p[2:-2]]
    check("선을 고른 이름의 겉면에만 앉힌다", len(k("a")) > 8 and all(k("a")) and not any(k("b")) and 0 < np.mean(k()) < 1)
    check("겉면에 앉힌 고리는 보이는 반쪽만 나온다", len(s) <= 2 and abs(end - 24 / px) < 3 and not back, f"폭 {end:.1f}, 원기둥 {24 / px:.1f}단위")
    return ok


if __name__ == "__main__":
    t = time.time()
    run()
    print(f"{'이상 없음' if ok else '실패가 있다'} ({time.time() - t:.1f}초)")
    sys.exit(0 if ok else 1)
