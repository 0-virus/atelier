"""손 점검: 뼈대의 길이와 좌우, 준 치수, 물건에 닿고 박힌 정도, 손끝이 고른 점에 오는지, 사람마다 다른지, 팔과 이어지는지, 겹침을 잡아내는지, 먼저 있는 것을 비키는지, 칠할 때 쓸 선이 제자리에 있는지 본다.
python -m grasptest"""
import contextlib, io, sys, time
from hand import *
from figure import _spine
import grasp

ok = True


def check(name, cond, detail=""):
    global ok
    print("통과" if cond else "실패!", name, detail)
    ok &= bool(cond)


def told(f, *a, **o):
    """결과와, 출력한 말"""
    with contextlib.redirect_stdout(io.StringIO()) as t:
        return f(*a, **o), t.getvalue()


quiet = lambda *a, **o: told(*a, **o)[0]


def says(f):
    """f가 ValueError로 알려 주는 말"""
    try:
        f()
    except ValueError as e:
        return str(e)
    return ""


def cm(says):
    """검사가 알린 말들 가운데 가장 깊은(뜬) cm"""
    return max([float(x.split("cm")[0].split()[-1]) for x in says if x[0] == "["], default=0.)


def run():
    r = np.random.default_rng(5)                                                    # 사람, 물건, 자리는 아무렇게나 고른다. 본보기로 삼을 값이 아니다
    unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
    span = lambda a, b: float(r.uniform(a, b))
    who = lambda **o: Hand(**{**dict(length=span(16.5, 20.5), breadth=span(7.2, 9.2), thick=span(2.4, 3.3), bony=span(.1, .9), taper=span(.9, 1.2)), **o})

    # 1. 뼈대와 치수
    check("크기를 안 주면 무엇을 정할지 알린다", all(w in says(Hand) for w in ("length", "breadth", "thick", "18.0~21.2")) and "thick" in says(lambda: Hand(length=18, breadth=8)))
    h, worst = who(), 0.
    lo, hi = np.moveaxis(grasp.RANGE, -1, 0)
    for f in range(5):
        P, E = h.chain(f, r.uniform(lo[f], hi[f], (60, 4)), .5)
        worst = max(worst, np.abs(np.linalg.norm(np.diff(P, axis=1), axis=-1) - h.L[f]).max(), np.abs(E @ np.swapaxes(E, -1, -2) - np.eye(3)).max(), np.abs(np.linalg.det(E) - 1).max())
    check("굽혀도 마디의 길이는 그대로이고 축은 늘 직각이다", worst < 1e-9, f"차이 {worst:.0e}")
    a, b = (h.on(sd).bend(.4, index=(8, 30, 40, 20), thumb=(30, 40, 10, 20)).flesh("a") for sd in "lr")
    q = r.uniform((-9, -12, -9), (9, 20, 5), (4000, 3))
    off = np.abs(a.m.gap()(q) - b.m.gap()(q * [-1, 1, 1])).max()
    check("오른손은 왼손의 거울상이다", all(np.allclose(x * [-1, 1, 1], y) for x, y in zip(map(a.world, a.bones[0]), map(b.world, b.bones[0]))) and off < 1e-3, f"겉면의 차이 {off:.0e}cm")
    size, flat = [], dict(thumb=(50, 10, 0, 0), index=(3, 0, 0, 0), middle=(0, 0, 0, 0), ring=(-3, 0, 0, 0), little=(-8, 0, 0, 0), cup=0)
    for h in (who(), who(length=12.4, breadth=6., thick=2.3, bony=0), who(length=21, breadth=9.8, thick=3.6, bony=.2)):
        far, k = h.on("l").bend(**flat).flesh("a").m.gap("a"), h.k

        def ends(i, *q):
            """격자의 점들 가운데 살 속에 든 것이 i축에서 차지하는 길이"""
            p = np.stack(np.meshgrid(*q, indexing="ij"), -1)
            return np.ptp(p[far(p) < 0][:, i])
        size.append((ends(1, np.linspace(.6, 1.3, 4) * k[0], np.linspace(0, 21, 421) * k[1], np.linspace(-.4, .2, 4) * k[2]) / h.k[1] / 17.93 - 1,
                     ends(0, np.linspace(-5, 5, 201) * k[0], np.linspace(7, 8.2, 7) * k[1], np.linspace(-1.2, .4, 7) * k[2]) / h.k[0] / 7.70 - 1,
                     ends(2, h.root[2, :1], h.root[2, 1:2], np.linspace(-3, 3, 401) * k[2]) / h.k[2] / 2.77 - 1))
    check("살을 붙인 손의 길이, 너비, 두께가 준 값과 맞는다", np.abs(size).max() < .07, " ".join(f"{x:+.1%}" for x in np.ravel(size)))
    same = dict(length=18., breadth=8., thick=2.8)
    knot = lambda o: (lambda h: h.W[1, 2] / h.W[1, 1])(Hand(**same, **o))              # 둘째 관절이 첫마디보다 얼마나 굵은가
    base, others = Hand(**same).on("l").bend(**flat).flesh("a").m.gap("a"), []
    q = r.uniform((-4, 0, -4), (6, 19, 2), (20000, 3))
    d = base(q)
    q, d = q[np.abs(d) < .3], d[np.abs(d) < .3]
    for o in (dict(bony=1.), dict(bony=0.), dict(taper=1.4), dict(fingers=(1.05, .95, 1, .9)), dict(thumb=1.12), dict(nail=(.4, 1.))):
        others.append(np.abs(Hand(**same, **o).on("l").bend(**flat).flesh("a").m.gap("a")(q) - d).max())
    check("크기가 같아도 사람마다 다른 손이 된다", min(others) > .06 and knot(dict(bony=1.)) > knot({}) > knot(dict(bony=0.)), " ".join(f"{x:.2f}cm" for x in others))

    # 2. 닿을 때까지 굽히기: 아무 데나, 아무 쪽으로 돌려 놓은 물건에
    def solid(kind):
        """물건, 그 겉면의 점, 손끝이 뻗을 쪽, 겉면이 보는 쪽"""
        o, turn = r.uniform(-20, 20, 3), r.uniform(-80, 80, 3)
        m, R, k = Clay(), _spine(*turn), 0.
        h = m.on(o, turn)
        if kind == "공":
            k = span(3.2, 12)
            h.ell("it", (0, 0, 0), k)
        elif kind == "막대":
            k = span(1., 4)
            h.tube("it", [(-40, 0, 0), (40, 0, 0)], k)
        elif kind == "판":
            h.box("it", (0, 0, -1), (50, 50, 2))
        else:
            h.box("it", (0, -14.5, -2), (50, 30, 4), round=.1)                       # 모서리가 손마디 조금 앞(y = .5)에 온다
        return m, o + R @ (0, 0, k), R @ (0, 1., 0), R @ (0, 0, 1.)
    grips = []
    for kind, sd in (("공", "r"), ("막대", "l"), ("판", "r"), ("모서리", "l")):
        m, p, to, up = solid(kind)
        h, how = who(), (m, "it", p, to, 0., (0, .5 if kind in "공판" else .85))
        g = h.on(sd).seat(*how).wrap(spread=3)
        if kind == "판":
            again, desk = h.on(sd).seat(*how).wrap(spread=3), (m, p, to, up)
            same = all(np.array_equal(getattr(g, k), getattr(again, k)) for k in ("q", "O", "B"))
        g.flesh("a", m)
        out = quiet(g.check)
        grips.append(g)
        check(f"{kind}에 다섯 손가락이 닿고 박히지 않는다", max(g.near.values()) < .15 and cm(out) < .3, f"가장 뜬 손가락 {max(max(g.near.values()), 0):.2f}cm, 겹친 데 {len(out)}군데 {cm(out)}cm")
    check("같은 입력이면 같은 손이다", same)
    n, g = len(m.rows), grips[-1].flesh("a", m).flesh("a", m)
    check("살을 다시 붙이면 앞의 것을 걷는다", len(m.rows) == n)
    err = (says(lambda: h.on("l").wrap()), says(lambda: h.on("l").seat(m, "없는 것", p, to)), says(lambda: h.on("l").seat(m, "it", p, up)))
    check("무엇이 잘못됐는지 알린다", "seat" in err[0] and "it" in err[1] and "along" in err[2])

    # 3. 손끝 대기: 고른 점에 그 손가락의 살이 온다
    m, c, k = Clay(), r.uniform(-9, 9, 3), span(1., 2.2)
    m.ell("it", c, k)
    p = dict(thumb=c - (0, k, 0), index=c + (0, k, 0))
    a = who().on("r").tips(m, "it", p, along=(.2, .6, -.7)).flesh("a", m)
    m, q = Clay().box("it", (0, 0, -1), (60, 60, 2)), dict(index=(2.2, 0, 0), middle=(0, .9, 0), ring=(-2.1, .1, 0))
    b = who(length=18.5, breadth=8.2).on("l").tips(m, "it", q, along=(0, 1, -.1)).flesh("a", m)
    miss = [float(np.abs(g.m.gap(g.tag(n))(np.array(x, float)))) for g, d in ((a, p), (b, q)) for n, x in d.items()]
    deep = [g.m.clash("a", "it").deep for g in (a, b)]
    check("집은 손끝과 짚은 손끝이 고른 점에 닿는다", max(miss) < .16 and max(deep) < .28, f"점에서 {max(miss):.2f}cm, 박힘 {max(deep):.2f}cm")

    # 4. 인물의 팔과 잇는다
    sc = Scene(None, 640, 480, eye=(40, 120, 260), look=(0, 95, 10), lens=45)
    f = sc.figure("f", height=span(160, 180), facing=span(-20, 20)).pose("stand").ground()
    m = Clay().box("desk", (0, 92, 40), (90, 4, 40))
    h = who()
    g = h.on("l", f).seat(m, "desk", (14, 94, 34), (-.2, 0, 1)).wrap().flesh("a", m)
    J = f.joints()["l_wrist"]
    check("손목의 자리와 방향이 뼈대와 같다", np.allclose(g.O, J[0]) and np.allclose(-J[1][:, 1], g.B[:, 1]) and np.allclose(sc.xy("f", "l_wrist"), sc.cam.project(g.O)) and
          np.linalg.norm(np.array(f.points()["l_fingertip"]) - g.world(g.bones[0][2][3])) < 5, f"손목의 각도 {tuple(round(x) for x in f.A['l_wrist'])}")
    far = h.on("r", f).place((-60, 60, 90), (0, 0, 1), (0, 1, 0))
    twist = h.on("r", f).place((-14, 100, 34), (0, -.2, -1), (0, 1, 0))
    check("못 미치는 자리와 꺾을 수 없는 손목을 알린다", any("못 미친다" in x for x in far.notes.values()) and any("범위를 넘어" in x for x in twist.notes.values()))
    m = Clay().ell("big", (8, 104, 58), 17)
    g = h.on("l", f).seat(m, "big", (22, 98, 68), (-.3, -.2, .9)).bend(.3).flesh("a", m)
    out, say = told(g.check, sc)
    check("팔이 다 펴져 못 미치면 그 까닭부터 말하고, 따라 나온 겹침은 묶고, 박힌 손가락을 닿았다고 하지 않는다",
          "못 미친다" in out[0] and "다 펴져" in out[0] and "clav" in out[0] and len(out) < 4 and "박힌 손가락은 엄지" in say, f"{len(out)}줄")
    m = Clay()
    for sd, x in (("l", -9), ("r", 9)):                                             # 두 손목이 서로 건너편에, 같은 높이에
        g = h.on(sd, f).place((x, 112, 34), (np.sign(x), 0, .2), (0, 0, 1)).bend(.3).flesh("a", m)
    out = quiet(g.check, sc)
    check("서로 뚫고 지나간 두 팔뚝을 잡아낸다", any("왼 팔뚝" in x and "겹쳤다" in x for x in out), next((x for x in out if "왼 팔뚝" in x), "")[:40])

    # 5. 겹친 깊이와 푸는 쪽
    worst = 0.
    for _ in range(6):
        a, b, p, d = span(1, 5), span(1, 5), r.uniform(-9, 9, 3), unit(r.normal(size=3))
        gap = span(-.8, .8) * min(a, b)
        side = unit(np.cross(d, r.normal(size=3)))
        m = Clay().ell("ball", p, a).tube("rod", [p + d * (a + b + gap) - side * 12, p + d * (a + b + gap) + side * 12], b)
        c = m.clash("ball", "rod")
        worst = max(worst, abs(c.deep + gap), np.linalg.norm(c.away + d))
    check("겹친 깊이(떨어진 거리)와 빠져나가는 쪽", worst < .06, f"차이 {worst:.3f}")
    m = Clay().tube("stem", [(0, -9, 0), (0, 0, 0)], 3)
    for n, x in (("one", -1), ("two", 1)):
        m.tube(n, [(x, 0, 0), (x, 9, 0)], 1, k=.5).sprout(n, "stem", (x, 1.5, 0), 3, .8)
    v = m.look(View(Sheet(200, 200)).cam)
    check("돋은 것은 줄기와 함께 부르고, 서로 맞닿아도 녹아 붙지 않는다", v.mask("one").any() and not (v.mask("one") & ~v.mask("stem")).any() and m.gap("stem")((0, 7, .3)) > .04 and m.gap("stem")((-1, 7, 0)) < -.9)

    # 6. 칠할 때 쓸 것: 선은 화면 안의 보이는 손 위에 있고, 멀거나 잘린 손에서도 멈추지 않는다
    g, count, stray = grips[1], [], 0.
    mid, look = g.world((0, 9, -1)), unit(g.B @ (.5, .4, .8))
    for dist, off, n in ((60, 0, 420), (60, 7, 200), (900, 0, 200), (60, 90, 120)):          # 가까이, 화면 끝에서 잘림, 멀리 작게, 화면 밖
        v = g.m.look(Camera(n, n, mid + look * dist + (off, 0, 0), mid + (off, 0, 0), 90, up=g.B[:, 1]))
        on, L = cv2.dilate(np.uint8(v.mask("a")), np.ones((5, 5), np.uint8)) > 0, g.lines(v)
        for l in L:
            assert len(l.pts) == len(l.deep) and np.isfinite(l.pts).all() and 0 <= l.deep.min() <= l.deep.max() <= 1 and l.kind and l.finger
            stray = max(stray, 1 - at(on, *l.pts.T).mean())
        count.append(len(L))
        assert np.isfinite(g.grain(v, 0)).all() and np.isfinite(g.grain(v, 90)).all()
    check("선은 보이는 손 위에만 있다", count[0] > 8 and count[3] == 0 and stray < .05, f"{count}개, 벗어난 몫 {stray:.1%}")
    p = quiet(g.peek, None, "work/hand.png", 240)
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    check("손만 크게 본 그림", im.shape == (240, 360, 3) and np.ptp(im[:, :240]) > 100, str(im.shape))

    # 7. 쥔 다음에 손대기, 먼저 있는 것 비키기, 닿은 선과 손톱
    g = grips[0]
    say = told(g.bend(index=g.q[1] - (0, 40, 40, 15)).flesh("a").check)[1]
    check("쥔 뒤에 하나만 펴도 나머지가 닿은 것을 안다", "닿은 손가락은 엄지, 중지, 약지, 새끼. 뜬 손가락은 검지" in say, say.split("\n")[0][-46:])
    g = grips[1]
    q, (t, n) = g.q.copy(), grasp._onto(g.far, g.world(g.bones[0][0][3]))              # 막대에 단추를 달고, 쥔 채 엄지로 누른다
    g.m.ell("button", t, .6)
    say = told(g.touch("button", {"thumb": t + n * .6}).flesh("a").check)[1]
    check("쥔 채 엄지만 다른 것에 대고, 그것과 견준다", np.array_equal(q[1:], g.q[1:]) and "button에 닿은 손가락은 엄지." in say and "it에 닿은 손가락은 검지, 중지, 약지, 새끼." in say and not g.notes, f"틈 {g.near[0]:.2f}cm")
    check("그 손가락이 못 미치는 점이면 알린다", any("못 미친다" in x for x in g.touch("button", {"thumb": t - n * .6}).notes.values()))
    (m, p, to, up), k = desk, .8
    side = np.cross(to, up)
    c = p + side * 6 + to * 7 + up * k
    m.ell("bead", c, k)
    g = who(length=17., breadth=7.6).on("l").tips(m, "bead", dict(thumb=c - to * k, index=c + to * k), along=side * .5 + to - up * .1).flesh("b", m)
    deep = {n: m.clash("b", n).deep for n in ("it", "a", "bead")}
    check("상과 그 위에 먼저 놓인 손을 비켜서 집는다", max(deep.values()) < .25 and deep["bead"] > 0, " ".join(f"{n} {d:+.2f}cm" for n, d in deep.items()))
    g, seen = grips[2], []
    for low in (0, 2.5):                                                            # 상을 짚은 손을 바로 위에서. 닿아 있을 때와, 상만 내려 손이 떠 있을 때
        m = Clay()
        m.rows = [[*r[:4], *(np.array(r[4:7]) - up * low), *r[7:]] for r in desk[0].pick("it")]
        seen.append(g.flesh("a", m).lines(m.look(Camera(300, 300, g.world((0, 10, 60)), g.world((0, 10, 0)), 90, up=to))))
    on, off = ({l.finger for l in L if l.kind == "touch"} for L in seen)
    check("닿은 선은 닿은 손가락에만 있다", len(on) == 5 and not off, f"닿은 손 {len(on)}개, 뜬 손 {len(off)}개")
    ring = [np.hypot(*(l.pts[0] - l.pts[-1])) / np.hypot(*np.diff(l.pts, axis=0).T).sum() for l in seen[0] if l.kind == "nail"]
    check("손톱 선은 뿌리와 양옆만 두른다", len(ring) == 5 and min(ring) > .25 and not any(l.kind == "tip" for l in seen[0]), "양 끝의 사이 ÷ 길이 " + " ".join(f"{x:.2f}" for x in ring))
    return ok


class Sheet:
    def __init__(s, w, h):
        s.w, s.h = w, h


if __name__ == "__main__":
    t = time.time()
    run()
    print(f"{'이상 없음' if ok else '실패가 있다'} ({time.time() - t:.1f}초)")
    sys.exit(0 if ok else 1)
