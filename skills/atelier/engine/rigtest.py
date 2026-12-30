"""뼈대, 입체, 카메라 점검. numpy와 Pillow만 있으면 돈다(그림 엔진이 없어도 된다).
python -m rigtest"""
import math, sys, tempfile
from pathlib import Path
import numpy as np
from figure import *
from figure import JOINTS, PARENT, ANGLE_KEYS, SWING_MAX, _kind

ok = True


def check(name, cond, detail=""):
    global ok
    print(("통과" if cond else "실패!"), name, detail)
    ok &= bool(cond)


def random_pose(f, r, frac=.9):
    """관절 범위 안에서 아무 자세"""
    kw = {}
    for k in ANGLE_KEYS:
        lim = LIMITS[_kind(k)]
        v = [r.uniform(lo, hi) * frac for lo, hi in lim]
        if _kind(k) in ("shoulder", "hip"):
            v[0] = r.uniform(0, float(np.interp(v[1], *SWING_MAX[_kind(k)])) * frac)
        kw[k] = tuple(v)
    return f.set(**kw)


def run():
    r = np.random.default_rng(3)

    # 1. 어떤 자세든 뼈 길이는 그대로이고, 목은 가슴과 머리에 붙어 있다
    f = Figure(170, 7.5)
    worst, neck = 0., 0.
    for _ in range(60):
        random_pose(f, r)
        J = f.joints()
        for j, p in JOINTS:
            if p:
                worst = max(worst, abs(np.linalg.norm(J[j][0] - J[p][0]) - np.linalg.norm(f.OFF[j])))
        nk = [p for p in f.parts() if p.name == "neck"][0]
        neck = max(neck, abs(np.linalg.norm(nk.pts - J["neck"][0], axis=1).min() - .032 * f.b))
    check("뼈 길이가 자세에 따라 변하지 않는다", worst < 1e-9, f"{worst:.2e}cm")
    check("목이 가슴과 머리 사이에 붙어 있다", neck < .5, f"{neck:.2f}cm")

    # 2. 키와 등신
    for n in (2.5, 4, 6, 7.5, 8):
        g = Figure(150, n).ground()
        P = g.points()
        top = max(p.pts[:, 1].max() for p in g.parts() if p.name == "head")
        check(f"{n}등신: 정수리가 키에 온다", abs(top - 150) < .6, f"{top:.1f}cm")
        check(f"{n}등신: 머리 길이 = 키/등신", abs(2 * g._head()[2][1] - 150 / n) < .01)

    # 3. 관절 범위를 넘으면 줄이고 알린다
    f = Figure().set(l_elbow=200, r_knee=-30, neck=(0, 120, 0), l_shoulder=(170, 180, 0))
    check("팔꿈치 범위", f.A["l_elbow"][0] == 150 and "l_elbow" in f.notes)
    check("무릎 범위", f.A["r_knee"][0] == 0 and "r_knee" in f.notes)
    check("목 돌림 범위", f.A["neck"][1] == 60)
    check("뒤로 든 팔의 범위", f.A["l_shoulder"][0] == 60, str(f.A["l_shoulder"]))
    f.set(l_elbow=90)
    check("범위 안으로 고치면 알림이 사라진다", "l_elbow" not in f.notes)
    try:
        f.set(l_elbo=10)
        check("틀린 관절 이름을 알린다", False)
    except KeyError:
        check("틀린 관절 이름을 알린다", True)

    # 4. 방향: 팔을 앞으로, 옆으로, 팔꿈치는 앞으로 굽고 무릎은 뒤로 굽는다
    f = Figure()
    S = f.points()["l_shoulder"]
    d = lambda a, b: (a - b) / np.linalg.norm(a - b)
    f.set(l_shoulder=(90, 0, 0))
    check("팔 앞으로(+z)", d(f.points()["l_wrist"], S) @ [0, 0, 1] > .99)
    f.set(l_shoulder=(90, 90, 0))
    check("왼팔 옆으로(+x)", d(f.points()["l_wrist"], S) @ [1, 0, 0] > .99)
    f.set(l_shoulder=(0, 0, 0), l_elbow=90)
    check("팔꿈치는 앞으로 굽는다", d(f.points()["l_wrist"], f.points()["l_elbow"]) @ [0, 0, 1] > .99)
    f.set(l_knee=90)
    check("무릎은 뒤로 굽는다", d(f.points()["l_ankle"], f.points()["l_knee"]) @ [0, 0, -1] > .99)
    f.set(neck=(30, 0, 0))
    check("고개를 숙이면 얼굴이 아래를 본다", f._head()[1][:, 2][1] < -.4)
    f.place(facing=90)
    check("facing=90이면 +x를 본다", f.joints()["pelvis"][1][:, 2] @ [1, 0, 0] > .99)

    # 5. 좌우 대칭: 같은 각도면 거울상
    f = random_pose(Figure(), r)
    sym = {k[2:]: v for k, v in f.A.items() if k.startswith("l_")}
    f.set(**{"r_" + k: v for k, v in sym.items()}, pelvis=(f.A["pelvis"][0], 0, 0), waist=(f.A["waist"][0], 0, 0), chest=(f.A["chest"][0], 0, 0),
          neck=(f.A["neck"][0], 0, 0), head=(f.A["head"][0], 0, 0))
    P = f.points()
    err = max(np.abs(P["l_" + k[2:]] * [-1, 1, 1] - P[k]).max() for k in P if k.startswith("r_"))
    check("왼쪽과 오른쪽이 거울상", err < 1e-9, f"{err:.1e}")

    # 6. 팔다리 뻗기(역운동학): 닿을 수 있는 점에는 닿는다
    errs = []
    for _ in range(25):
        src = random_pose(Figure(), r, .7)
        dst = Figure()
        dst.set(**{k: v for k, v in src.A.items() if _kind(k) in ("pelvis", "waist", "chest", "clav")})
        for limb, end in (("l_arm", "l_wrist"), ("r_arm", "r_wrist"), ("l_leg", "l_ankle"), ("r_leg", "r_ankle")):
            T = src.points()[end]
            side, kind = limb.split("_")
            pole = src.points()[f"{side}_elbow" if kind == "arm" else f"{side}_knee"]
            dst.reach(limb, T, pole=pole)
            errs.append(np.linalg.norm(dst.points()[end] - T))
    check("팔다리 끝이 목표에 닿는다", max(errs) < .6, f"최대 {max(errs):.2f}cm")
    f = Figure().reach("l_arm", (200, 150, 0))
    check("닿지 않으면 알린다", "l_arm_reach" in f.notes)

    # 7. 시선
    f = Figure().set(chest=(10, 15, 0))
    T = np.array([60, 120, 150.])
    f.look(T)
    c, R, _ = f._head()
    ang = math.degrees(math.acos(R[:, 2] @ (T - c) / np.linalg.norm(T - c)))
    check("얼굴이 목표를 본다", ang < 1, f"{ang:.2f}도")

    # 8. 카메라: 보는 점은 화면 가운데, 평행선은 소실점에서 모인다, 지평선은 눈높이
    cam = Camera(1000, 700, eye=(80, 160, 500), look=(0, 70, 0), lens=35, shift=(0, 40))
    x, y = cam.project([0, 70, 0])
    check("보는 점이 화면 가운데(+shift)", abs(x - 500) < 1e-6 and abs(y - 390) < 1e-6)
    v = np.array(cam.vanish([1, 0, 0]))
    far = cam.project(np.array([0, 0, 0]) + np.array([-1e10, 0, 0]))
    check("소실점", np.abs(v - far).max() < .1)
    hz = cam.horizon()
    check("지평선 = 눈높이에 있는 먼 점", abs(cam.project([1e6 * cam.f[0], 160, 1e6 * cam.f[2]])[1] - hz) < .1)

    # 9. 상자: 앞, 위, 옆 세 면이 보이면 모서리 9개가 보인다
    sc = Scene(None, 1000, 800, eye=(150, 220, 300), look=(0, 20, 0), lens=40)
    b = sc.add(Box((0, 0, 0), (60, 40, 50), name="box"))
    vis = [v for _, _, v, _ in b.curves(sc.cam)]
    check("상자에서 보이는 모서리", sum(vis) == 9 and len(vis) == 12, f"{sum(vis)}/{len(vis)}")
    check("상자 안의 점", b.inside([0, 20, 0]) > 0 and b.inside([0, 50, 0]) < 0)

    # 10. 회전체의 윤곽선: 시선이 겉면을 스치는 자리이고, 원기둥이면 실루엣의 옆선이다
    worst = 0.
    for obj in (Cylinder((100, 0, 30), 15, 20), bowl((100, 0, 30), d=30, h=14), bottle((100, 0, 30), 10, 30)):
        for nm, P, _, _ in obj.curves(sc.cam):
            if "contour" in nm:
                q = P - obj.at
                th = np.arctan2(q[:, 2], q[:, 0])
                n = np.c_[np.cos(th), -np.interp(q[:, 1], obj.yy, obj._slope()), np.sin(th)]
                v = P - sc.cam.eye
                worst = max(worst, np.abs((n * v).sum(1) / np.linalg.norm(n, axis=1) / np.linalg.norm(v, axis=1)).max())
    check("회전체 윤곽선에서 시선이 겉면을 스친다", worst < 1e-6, f"{worst:.1e}")
    cy = Cylinder((0, 0, 0), 20, 60, name="cy")
    from figure import _hull
    H = _hull(sc.cam.project(np.vstack([cy.ring(20, y, 720) for y in np.linspace(0, 60, 40)])))
    gap = 0.
    for nm, P, _, _ in cy.curves(sc.cam):
        if "contour" in nm:
            q = sc.cam.project(P)
            e = H[np.r_[1:len(H), 0]] - H
            t = np.clip(((q[:, None] - H[None]) * e[None]).sum(-1) / (e * e).sum(-1)[None], 0, 1)
            gap = max(gap, np.linalg.norm(q[:, None] - (H[None] + t[..., None] * e[None]), axis=-1).min(1).max())
    check("원기둥의 옆선이 실루엣 가장자리에 있다", gap < .5, f"{gap:.2f}단위")
    bw = sc.add(bowl((100, 0, 30), d=30, h=14, name="bowl"))
    rim = [v for nm, P, v, _ in bw.curves(sc.cam) if nm == f"bowl_ring{len(bw.rr) - 1}"][0]
    check("위에서 본 그릇 입구는 다 보인다", np.all(rim))

    # 10b. 기운 회전체와 우산: 윤곽선은 여전히 접선이고, 우산대는 덮개 한가운데를 지난다
    worst = 0.
    for obj in (Cylinder((0, 60, 0), 3, 80, tilt=35, toward=60), bowl((30, 0, 20), d=20, h=9)):
        obj = Lathe(obj.at, obj.profile, obj.open, tilt=25, toward=-40) if obj.tilt == 0 else obj
        for nm, P, _, _ in obj.curves(sc.cam):
            if "contour" in nm:
                q = (P - obj.at) @ obj.R
                th = np.arctan2(q[:, 2], q[:, 0])
                n = np.c_[np.cos(th), -np.interp(q[:, 1], obj.yy, obj._slope()), np.sin(th)] @ obj.R.T
                v = P - sc.cam.eye
                worst = max(worst, np.abs((n * v).sum(1) / np.linalg.norm(n, axis=1) / np.linalg.norm(v, axis=1)).max())
    check("기운 회전체의 윤곽선도 겉면을 스친다", worst < 1e-6, f"{worst:.1e}")
    um = umbrella((0, 100, 0), d=100, shaft=85, tilt=20, toward=30)
    can, stick = um.items
    top = can.world([0, can.yy.max(), 0])
    off = np.linalg.norm(np.cross(top - stick.at, stick.axis()))
    check("우산대가 덮개 가운데를 지난다", off < 1e-6 and np.dot(stick.axis(), [0, 1, 0]) < .95)
    check("기운 원기둥 안의 점", Cylinder((0, 0, 0), 5, 50, tilt=90, toward=90).inside([25, 0, 0]) > 4)

    # 11. 검사: 바닥에 묻힘, 뜸, 물건을 뚫음, 두 사람이 겹침
    sc = Scene(None, 1200, 800, eye=(0, 140, 600), look=(0, 80, 0))
    t = sc.add(table((0, 0, 0), (100, 60), 74))
    a = sc.figure("a", at=(0, 70)).pose("stand").ground()
    check("서 있는 사람은 문제가 없다", not sc.audit(), str(sc.audit()))
    a.place(y=a.root[1] - 10)
    check("바닥에 묻힌 발", any("묻혀" in x for x in sc.audit()))
    a.ground(12)
    check("떠 있는 발", any("떠 있다" in x for x in sc.audit()))
    a.ground().place(at=(0, 48), facing=180).set(waist=(30, 0, 0), chest=(20, 0, 0))
    a.reach("r_arm", (15, 72, 18), end="palm")
    check("탁자를 뚫은 손", any("table" in x and "들어가" in x for x in sc.audit()), str(sc.audit()))
    a.reach("r_arm", (15, 75.5, 18), end="palm")
    check("탁자 위에 얹은 손은 괜찮다", not any("들어가" in x for x in sc.audit()), str(sc.audit()))
    check("탁자에 손을 짚는 자세가 닿는다", not a.notes, str(a.notes))
    sc.figure("b", at=(5, 52), facing=0).pose("stand").ground()
    check("두 사람이 겹침", any("두 사람" in x for x in sc.audit()))
    sc.items["b"].place(at=(90, 52))
    check("떨어지면 괜찮다", not any("두 사람" in x for x in sc.audit()))
    sit = Scene(None, 1200, 800, eye=(0, 140, 600), look=(0, 80, 0))
    sit.add(chair((0, 0, 0), seat=45))
    s_ = sit.figure("s", at=(0, 4)).pose("sit").ground(45, on="seat")
    check("의자에 앉은 사람은 떠 있지 않다", not sit.audit(), str(sit.audit()))

    # 11b. 옷과 가림: 외투 밑의 허벅지는 안 보이고 밑단 아래 정강이는 보인다. 앞에 선 사람이 뒤의 창턱을 가린다
    vs = Scene(None, 1000, 800, eye=(0, 130, 520), look=(0, 90, 0), lens=40)
    vs.add(Box((0, 0, -60), (300, 90, 10), name="ledge"))
    p = vs.figure("p", at=(0, 0)).pose("stand").ground().wear(hem=1.3, bulk=1.15)
    thigh, shin = vs.visible("p", "l_thigh").sum(), vs.visible("p", "l_shin").sum()
    check("외투가 허벅지를 덮고 정강이 아래는 보인다", thigh == 0 and shin > 50, f"{thigh}, {shin}")
    led, body = vs.visible("ledge"), vs.mask(["p"])
    check("앞에 선 사람 자리는 창턱 마스크에서 빠진다", not (led & body).any() and led.sum() > 1000)
    check("칠하는 순서는 먼 것부터", vs.order() == ["ledge", "p"])
    y = float(np.nonzero(led.any(1))[0].mean())
    runs = clip([(0, y), (1000, y)], led)
    check("창턱을 가로지르는 획이 사람 앞에서 끊긴다", len(runs) >= 2 and all(not body[int(round(y)), int(round(x))] for r_ in runs for x, _ in r_))
    cs = vs.contour("p", visible=True)
    m = vs.mask(["p"])
    ys, xs = np.nonzero(m)
    box = np.ptp(cs[0], axis=0)
    rest = sum(np.hypot(*np.diff(q, axis=0).T).sum() for q in cs[1:])
    main = np.hypot(*np.diff(cs[0], axis=0).T).sum()
    lo_, hi_ = cs[0].min(0), cs[0].max(0)
    inner = all(((q >= lo_ - 1) & (q <= hi_ + 1)).all() for q in cs[1:])
    check("한 사람의 바깥선은 한 줄이고, 나머지는 그 안의 틈(팔과 몸 사이)이다", inner and rest < .25 * main and abs(box[0] - np.ptp(xs)) < 3 and abs(box[1] - np.ptp(ys)) < 3,
          f"{len(cs)}줄, 나머지 {rest / main:.0%}")

    # 11c. 얼굴, 머리카락, 목도리, 장갑, 모자
    fs = Scene(None, 1000, 800, eye=(0, 150, 260), look=(0, 150, 0), lens=70)
    a = fs.figure("a", at=(0, 0)).pose("stand").ground().style(hair="short", eyes="open")
    a.wear(hem=1.2, scarf=True, gloves="mitten", hat="beanie").hand("l", "grip")
    lab, names = fs.zmap()
    at_ = lambda k: names[lab[int(round(fs.xy("a", k)[1])), int(round(fs.xy("a", k)[0]))] - 1][1]
    check("앞에서 보면 눈과 입은 머리카락에 덮이지 않는다", at_("l_eye") in ("head", "jaw") and at_("lips") in ("jaw", "head", "nose"), f"{at_('l_eye')}, {at_('lips')}")
    check("이마 위는 모자, 정수리 방울도 보인다", fs.visible("a", "hat").sum() > 50 and fs.visible("a", "hat_pom").sum() > 5)
    check("목도리 끝이 앞에서 보인다", fs.visible("a", ("scarf_tail0", "scarf_tail1")).sum() > 30)
    check("벙어리장갑이 네 손가락을 덮는다", fs.visible("a", tuple(f"{s_}_finger{i}" for s_ in "lr" for i in range(4))).sum() == 0)
    check("손 모양 grip", a.A["l_hand"][0] == .9 and a.A["l_thumb"][0] == .85)
    feats = {nm for nm, _, _, k in a.curves() if k == "feature"}
    check("얼굴 선(눈썹, 눈, 코, 입술, 귀)", {"l_brow", "r_brow", "nose", "lips", "l_ear_rim"} <= feats and {"l_eye_up", "l_eye_lo"} <= feats)
    folds = {nm for nm, _, _, k in a.curves() if k == "fold"}
    check("옷 선(깃, 여밈, 단추, 소맷부리)", {"lapell", "opening", "button0", "l_cuff"} <= folds)
    n0 = fs.cam.project(a.points()["nose_tip"])[0] - fs.cam.project(a.points()["head_c"])[0]
    a.set(neck=(0, 40, 0))
    n1 = fs.cam.project(a.points()["nose_tip"])[0] - fs.cam.project(a.points()["head_c"])[0]
    check("고개를 돌리면 코도 따라 돈다", abs(n0) < 1 and n1 > 5, f"{n0:.1f} -> {n1:.1f}")
    a.set(neck=(0, 0, 0)).place(facing=180)
    check("등 뒤에서는 목도리 끝이 외투에 가린다", fs.visible("a", ("scarf_tail0", "scarf_tail1")).sum() == 0)
    check("등 뒤에서는 얼굴 선이 안 보인다", not fs.lines(kinds=("feature",), names=["a"]) or
          all(L["part"].endswith("ear_rim") for L in fs.lines(kinds=("feature",), names=["a"])))

    # 12. 저장하고 다시 불러오면 같은 안내선, 같은 실루엣
    sc.add(Group([Box((-120, 0, -40), (30, 30, 30), name="g1"), bottle((-120, 30, -40), name="g2")], "stack"))
    sc.add(umbrella((150, 100, 40), tilt=15, toward=-30))
    sc["a"].wear(hem=1.1)
    with tempfile.TemporaryDirectory() as d:
        sc.save(folder=d)
        s2 = Scene.load(name="scene", folder=d)
        L1, L2 = sc.lines(hidden=True), s2.lines(hidden=True)
        same = len(L1) == len(L2) and all(np.array_equal(p["pts"], q["pts"]) for p, q in zip(L1, L2))
        check("저장했다 불러온 장면이 같다", same and np.array_equal(sc.mask(), s2.mask()))
        img = np.full((800, 1200, 3), 240, np.uint8)
        rep = sc.check(img, str(Path(d) / "check.jpg"))
        check("검사 그림을 만든다", (Path(d) / "check.jpg").stat().st_size > 1000 and isinstance(rep, list))

    # 13. 안내선 긋기는 c.stroke만 쓴다
    class Rec:
        w, h = 1200, 800
        log = []

        def stroke(s, *a, **k):
            s.log.append(a)
    n = sc.trace(Rec(), r=np.random.default_rng(0))
    check("안내선을 획으로 긋는다", n == len(Rec.log) > 30, f"{n}획")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
