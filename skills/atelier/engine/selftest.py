"""엔진 점검: 모든 도구를 (1) 한꺼번에, (2) 잘게 끊어 칠한 결과가 비트 단위로 같은지 본다. 도구 견본도 work/tools.jpg로 남긴다.
뼈대, 입체, 카메라(rigtest), 덩어리와 빛(formtest), 재료별 칠하기(mediumtest), 손(grasptest)도 점검하고, 안내선을 실제 캔버스에 그어 채색 전 검사 견본을 work/check.jpg로 남긴다.
python -m selftest"""
import sys, time
from hand import *
import formtest, grasptest, mediumtest, rigtest


def chart(c):
    A, B = srgb("#3d6f8e"), srgb("#b0603a")
    for i, tool in enumerate(TOOL):
        x, y = 20 + (i % 4) * 245, 24 + (i // 4) * 118
        if tool in ("rag", "eraser", "mop", "glaze"):
            c.stroke("flat", [(x, y + 36), (x + 200, y + 36)], 60, A, B)
        ink = c.ground if tool in ("rag", "eraser") else B if tool == "glaze" else A
        if tool == "area":
            c.stroke(tool, [(x, y), (x + 100, y + 4), (x + 90, y + 74), (x + 6, y + 70)], 22, A, resist=[[(x + 30, y + 25), (x + 60, y + 25), (x + 45, y + 50)]])
            c.stroke(tool, [(x + 70, y + 20), (x + 215, y + 10), (x + 205, y + 80), (x + 80, y + 70)], 30, B, A, wet=12, grade=1.)
        else:
            w = dict(pencil=2, pen=2, coal=3, round=9).get(tool, 24)
            c.stroke(tool, [(x, y + 20), (x + 100, y + 8), (x + 210, y + 24)], w, ink)
            c.stroke(tool, [(x, y + 58), (x + 110, y + 46), (x + 210, y + 64)], w, ink, B if tool == "aqua" else None, **(dict(wet=8, grade=1.) if tool == "aqua" else {}))


if __name__ == "__main__":
    t = time.time()
    (HERE / "work").mkdir(exist_ok=True)
    for surface in SURFACE:
        a, b = (Canvas(1000, 620, surface, "#f2f2f2", scale=1.6) for _ in range(2))
        chart(a)
        a.flush()
        for rec in a.log:                               # 영상처럼 한 획씩, 여러 번에 나누어
            p = b.prepare(rec)
            cut = [0, p["n"] // 3, p["n"] // 2, p["n"]]
            for i, j in zip(cut, cut[1:]):
                b.run(p, i, j)
        same = all(np.array_equal(getattr(a, q), getattr(b, q)) for q in "CHM")
        print(surface, "일치" if same else "불일치!", f"{time.time() - t:.1f}초")
        if surface == "paper":
            a.view("work/tools.jpg", width=1600)
        if not same:
            sys.exit(1)
    for bad in ([(-300, -300), (-200, -250)], [(5, 5), (5, 5)], [(990, 300), (1400, 320)]):    # 화면 밖, 점 하나, 가장자리
        for tool in TOOL:
            a.stroke(tool, bad, 20, (.2, .2, .2))
    a.flush()
    assert np.isfinite(a.C).all()
    for q in (rigtest, formtest, mediumtest, grasptest):
        if not q.run():
            sys.exit(1)
        print(q.__name__, f"이상 없음 {time.time() - t:.1f}초")
    c = Canvas(1000, 700, "paper", "#f2efe8", scale=1.2)    # 안내선을 획으로 긋고, 그 캔버스로 채색 전 검사를 한다
    sc = Scene(c, eye=(-60, 135, 520), look=(0, 80, 0), lens=40)
    sc.add(table((20, 0, -10), (100, 60), 74))
    sc.add(chair((-58, 0, -10), seat=45, turn=90))
    sc.add(bowl((30, 74, -10), d=18, h=8))
    a = sc.figure("a", height=165, at=(-58, -10), facing=90).pose("sit").ground(45, on="seat")
    a.reach("l_arm", (-8, 77, -20), end="palm").look(sc["bowl"].at + [0, 8, 0])
    b = sc.figure("b", height=176, at=(94, 20), facing=-115).pose("stand").ground()
    b.reach("r_arm", (62, 96, 2), end="palm").look(a.points()["eyes"])
    n = sc.trace(c, width=1.2, color=srgb("#5a5550"), flow=.25, r=np.random.default_rng(2))
    sc.check(c, "work/check.jpg")
    r = np.random.default_rng(3)                                  # 뼈대의 점 위에 직접 고른 모양으로 칠해 본다
    o = lambda k, x, y: np.array(sc.xy("b", k)) + np.array([x, y]) * sc.size("b", "chest", 1.)
    coat = blob(c, [o("neck", -6, -1), o("chest", -13, -6), o("waist", -11, 0), o("pelvis", -13, 30), o("pelvis", 13, 30),
                    o("waist", 11, 0), o("chest", 13, -6), o("neck", 6, -1)])
    base(c, coat, srgb("#c88a9b"), r)
    tone(c, coat, srgb("#7d5a78"), r, (1, .5), 12)
    arm = poly(c, tube([o("r_shoulder", 0, 2), o("r_elbow", 0, 0), o("r_wrist", 0, 0)], [12, 10, 8]))
    base(c, arm, srgb("#c88a9b"), r)
    line(c, [o("r_elbow", -4, 0), o("r_elbow", 0, 2), o("r_elbow", 4, 0)], 1.2, srgb("#7d5a78"), r)
    knit(c, coat, srgb("#a8708a"), r, math.pi / 2, gap=6, L=5, w=1)
    assert len(cr([(0, 0), (10, 0), (10, 10)], 4)) == 12 and coat.sum() > 2000 and arm.sum() > 300
    c.view("work/person.jpg")
    sk = []                                                       # 구도 스케치를 번호 붙인 한 장으로 모은다
    for i, g in enumerate(("#c9c4d6", "#b9c9c0", "#d8c6b4")):
        k = Canvas(300, 200, "paper", g, scale=1)
        k.stroke("pencil", [(30, 150), (150, 60 + 30 * i), (270, 150)], 3, srgb("#4a4550"))
        sk.append(k)
    p = sheet(sk, "work/sketches.jpg", width=400)
    assert 0 < share(sc, "b") < 1
    assert p.exists()
    assert n > 50 and np.isfinite(c.C).all()
    print("이상 없음")
