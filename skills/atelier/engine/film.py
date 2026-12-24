"""과정 영상. 저장된 획 기록을 앞 단계 화면 위에 순서대로 다시 칠하며 찍고, 단계마다 실제 저장본과 비트 단위로 비교한다.
한 번 재생하면서 두 편을 함께 찍는다: 캔버스만 담은 것(c_*)과 해설을 붙인 것(n_*).

python -m film check            plan.json 점검(빠진 항목, 글자 넘침, 대비, 없는 글리프)
python -m film <단계> 10,50     그 프레임만 work/f_*.jpg로 본다 (intro, outro도 된다)
python -m film all              전부 찍고 잇고 검사한다 -> work/film/canvas.mp4, narrated.mp4"""
import os, subprocess, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
if os.name == "nt":                                                              # 다른 작업을 방해하지 않게 낮은 우선순위로
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)    # -1: 자기 프로세스
import atelier
from atelier import *
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

atelier.POOL = ThreadPoolExecutor(3)
cv2.setNumThreads(3)
OUT = HERE / "work" / "film"
OUT.mkdir(parents=True, exist_ok=True)
FF = imageio_ffmpeg.get_ffmpeg_exe()
FPS, FW, FH, TAIL, HOLD = 30, 1920, 1080, 36, 75
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
STAGES, TH = PLAN["stages"], PLAN["theme"]
KEYS = [s["key"] for s in STAGES]
CV = [s.get("canvas", "main") for s in STAGES]
NEED = ("backdrop", "ink", "dim", "accent", "font_title", "font_body")             # 기본값을 두지 않는다. 작품마다 정한다
assert all(k in TH for k in NEED), f"theme에 필요한 항목: {NEED}"
LABEL = {"tools": "도구", "paint": "재료", "count": "획", **TH.get("labels", {})}
NAME = {**dict(flat="납작붓", filbert="둥근납작붓", round="둥근붓", dry="마른붓", knife="나이프", mop="블렌딩붓", wash="넓은붓", coal="목탄", glaze="투명 덧칠",
        rag="헝겊", gouache="납작붓", pencil="연필", pen="펜", chalk="파스텔", eraser="지우개", aqua="물붓", area="넓은 물붓"), **TH.get("tool_names", {})}
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
rgba = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (255,)
INK, DIM, ACC = (rgba(TH[k]) for k in ("ink", "dim", "accent"))
ROLE = dict(ink=INK, dim=DIM, accent=ACC)
_ff = {}


def imread(p):
    im = cv2.imdecode(np.fromfile(str(HERE / p), np.uint8), cv2.IMREAD_COLOR)
    assert im is not None, f"그림을 읽을 수 없다: {p}"
    return im


def imwrite(p, im):
    Path(p).write_bytes(cv2.imencode(Path(p).suffix, im, [1, 90] if str(p).endswith("jpg") else [])[1].tobytes())


def backdrop(v=None):
    """'#rrggbb' 또는 그림 파일. 그림은 화면을 꽉 채우게 자른다."""
    v = v or TH["backdrop"]
    if v.startswith("#"):
        return np.full((FH, FW, 3), rgba(v)[2::-1], np.uint8)
    im = imread(v)
    s = max(FW / im.shape[1], FH / im.shape[0])
    im = cv2.resize(im, (math.ceil(im.shape[1] * s), math.ceil(im.shape[0] * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y, x = (im.shape[0] - FH) // 2, (im.shape[1] - FW) // 2
    return im[y:y + FH, x:x + FW].copy()


def fontfile(name):
    if Path(name).is_absolute() or (HERE / name).exists():
        return HERE / name
    for d in ("C:/Windows/Fonts", Path.home() / "AppData/Local/Microsoft/Windows/Fonts", "/usr/share/fonts", "/usr/local/share/fonts", Path.home() / ".fonts", "/System/Library/Fonts", "/Library/Fonts", Path.home() / "Library/Fonts"):
        for f in Path(d).rglob(name) if Path(d).exists() else ():
            return f
    raise FileNotFoundError(f"글꼴이 없다: {name}")


def font(kind, size, w=None):
    """kind: title | body"""
    w = w or TH.get(f"weight_{kind}", 500 if kind == "title" else 400)
    if (kind, size, w) not in _ff:
        f = ImageFont.truetype(str(fontfile(TH[f"font_{kind}"])), int(size))
        try:
            f.set_variation_by_axes([w if b"eight" in a["name"] or a["name"] == "Weight" else a["default"] for a in f.get_variation_axes()])
        except OSError:                                                          # 가변 글꼴이 아니다
            pass
        _ff[kind, size, w] = f
    return _ff[kind, size, w]


def wrap(text, f, width):
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            t = (line + " " + word).strip()
            if line and f.getlength(t) > width:
                out.append(line)
                line = word
            else:
                line = t
        out.append(line)
    return out


# ───────────────────────── 화면 배치 ─────────────────────────
def layout():
    """캔버스 자리와 글 자리. 옆으로 아주 긴 그림만 글을 아래에 둔다. theme.panel로 right/left/bottom을 정할 수도 있다."""
    c = PLAN["canvases"]["main"]
    A, side = c["w"] / c["h"], TH.get("panel")
    side = side or ("bottom" if A > 1.75 else "right")
    if side == "bottom":
        h = min(770, 1800 / A)
        w = h * A
        return side, (int((FW - w) / 2), 44, int(w) // 2 * 2, int(h) // 2 * 2), (60, int(44 + h) + 28, FW - 120, FH - int(44 + h) - 56)
    h = min(960, 1440 / A)
    w = h * A
    pw = min(FW - 48 - w - 42 - 50, 520)
    x = (FW - w - 42 - pw) / 2 if w < 1300 else 48
    cx, px = (x, x + w + 42) if side == "right" else (FW - x - w, FW - x - w - 42 - pw)
    return side, (int(cx), int((FH - h) / 2), int(w) // 2 * 2, int(h) // 2 * 2), (int(px), 0, int(pw), FH)


SIDE, SLOT, PANEL = layout()


def fit(name):
    """그 캔버스가 놓일 자리(본 캔버스 자리 안에 가운데로)"""
    c, (x, y, w, h) = PLAN["canvases"][name], SLOT
    s = min(w / c["w"], h / c["h"])
    W, H = int(c["w"] * s) // 2 * 2, int(c["h"] * s) // 2 * 2
    return x + (w - W) // 2, y + (h - H) // 2, W, H


def onwall(bg, view_, box):
    """배경에 캔버스를 건다. theme.shadow(0~1)가 있으면 그림자를 넣는다."""
    x, y, w, h = box
    im = bg.copy()
    if TH.get("shadow"):
        sh = np.zeros((FH, FW), np.float32)
        cv2.rectangle(sh, (x + 6, y + 14), (x + w + 10, y + h + 20), 1, -1)
        im = np.clip(im * (1 - TH["shadow"] * cv2.GaussianBlur(sh, (0, 0), 14)[..., None]), 0, 255).astype(np.uint8)
    if view_ is not None:
        im[y:y + h, x:x + w] = view_
    return im


def lay(img, P, a=1., x=0, y=0):
    """RGBA 층을 얹는다"""
    h, w = P.shape[:2]
    al = P[..., 3:] / 255 * a
    box = img[y:y + h, x:x + w]
    box[:] = (box * (1 - al) + P[..., 2::-1] * al + .5).astype(np.uint8)


def layer(draw, w=FW, h=FH):
    im = Image.new("RGBA", (w, h), (*INK[:3], 0))
    draw(ImageDraw.Draw(im))
    return np.array(im).astype(np.float32)


def to8(c):
    return LUT[np.clip(np.asarray(c) * 4095, 0, 4095).astype(int)][..., ::-1]     # 선형 RGB -> BGR


def strokes(log):
    return [r for r in log if r[0] == "s"]


def readlog(key):
    with open(HERE / "work" / f"{key}.log", "rb") as f:
        return pickle.load(f)


def dabs(log):
    """이 단계에서 실제로 많이 쓴 색 여섯 가지"""
    rec = [r for r in strokes(log) if r[1] not in ("mop", "rag", "eraser")] or strokes(log)
    a = np.array([r[3] * (np.hypot(*np.diff(r[2], axis=0).T).sum() + 2) for r in rec])
    col = to8(np.array([r[4] for r in rec])).astype(np.uint8)
    lab = cv2.cvtColor(col[None], cv2.COLOR_BGR2LAB)[0][np.random.default_rng(0).choice(len(rec), 3000, p=a / a.sum())].astype(np.float32)
    k = min(6, len(np.unique(lab, axis=0)))
    cv2.setRNGSeed(1)
    cen = cv2.kmeans(lab, k, None, (3, 40, .5), 3, cv2.KMEANS_PP_CENTERS)[2]
    return cv2.cvtColor(cen[np.argsort(cen[:, 0])][None].astype(np.uint8), cv2.COLOR_LAB2BGR)[0]


def panel(i, log):
    """설명판. (RGBA, 글이 넘쳤는가)"""
    s, (_, _, w, h) = STAGES[i], PANEL
    im = Image.new("RGBA", (w, h), (*INK[:3], 0))
    d = ImageDraw.Draw(im)
    low = SIDE == "bottom"
    tw = int(w * .56) if low else w
    y = 0 if low else 150
    d.text((0, y + (12 if low else 0)), f"{i + 1:02d}", font=font("title", 30), fill=ACC)
    f = next((g for z in (42, 36, 30) if (g := font("title", z)).getlength(s["title"]) <= tw - 60), font("title", 26))
    d.text((60, y) if low else (0, y + 44), s["title"], font=f, fill=INK)
    y, bottom = (y + 66, h) if low else (y + 136, 590)
    for line in wrap(s["body"], font("body", 22), tw):
        d.text((0, y), line, font=font("body", 22), fill=INK)
        y += 35
    over = y > bottom + 6 or f.getlength(s["title"]) > tw
    cnt = {}
    for r in strokes(log):
        n = NAME.get(r[1], r[1])
        cnt[n] = cnt.get(n, 0) + 1
    tools = s.get("tools") or " · ".join(t for t, n in sorted(cnt.items(), key=lambda q: -q[1])[:3] if n > .02 * sum(cnt.values()))
    x, y1, y2 = (int(w * .62), 0, 64) if low else (0, 610, 700)
    d.text((x, y1), LABEL["tools"], font=font("body", 17), fill=DIM)
    d.text((x, y1 + 25), tools, font=font("body", 20), fill=INK)
    d.text((x, y2), LABEL["paint"], font=font("body", 17), fill=DIM)
    for k, col in enumerate(dabs(log)):
        q = (x + k * 48, y2 + 32)
        d.rounded_rectangle((*q, q[0] + 36, q[1] + 36), TH.get("swatch_radius", 18), fill=(*map(int, col[::-1]), 255), outline=DIM)
    return np.array(im).astype(np.float32), over


def counter(i, count, frac):
    w = PANEL[2] if SIDE != "bottom" else int(PANEL[2] * .16)

    def draw(d):
        d.text((0, 0), LABEL["count"], font=font("body", 17), fill=DIM)
        d.text((0, 22), f"{count:,}", font=font("title", 34), fill=INK)
        u = w / len(KEYS)
        for s in range(len(KEYS)):
            d.rectangle((s * u, 96, s * u + max(u - 3, 1), 99), fill=(*DIM[:3], 90))
            q = 1 if s < i else frac if s == i else 0
            if q:
                d.rectangle((s * u, 96, s * u + max((u - 3) * q, 1), 99), fill=ACC)
    return layer(draw, w, 104), ((PANEL[0], 850) if SIDE != "bottom" else (PANEL[0] + PANEL[2] - w, PANEL[1]))


def view(c, cx, cy, z, VW, VH):
    H, W = c.H.shape
    bw, bh = W / z, H / z
    x0, y0 = np.clip(cx * c.k - bw / 2, 0, W - bw), np.clip(cy * c.k - bh / 2, 0, H - bh)
    ix, iy = max(int(x0) - 2, 0), max(int(y0) - 2, 0)
    jx, jy = min(int(x0 + bw) + 3, W), min(int(y0 + bh) + 3, H)
    im = c.look((ix / c.k, iy / c.k, jx / c.k, jy / c.k))
    s, t = 2 * VW / bw, 2 * VH / bh
    M = np.float32([[s, 0, (ix - x0) * s + .5 * s - .5], [0, t, (iy - y0) * t + .5 * t - .5]])
    big = cv2.warpAffine(im, M, (2 * VW, 2 * VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(big, (VW, VH), interpolation=cv2.INTER_AREA), (x0 / c.k, y0 / c.k, VW / bw * c.k)


def sprite(img, tx, ty, tool, wpx, col, sc, alpha, lift, tilt):
    """손에 든 도구. (tx, ty)는 화면에서 도구 끝이 닿는 자리. 자루 색은 theme.handle"""
    S, N = 2, 520
    ox = oy = 90
    rgb, al = np.zeros((N * S, N * S, 3), np.uint8), np.zeros((N * S, N * S), np.uint8)
    a = math.radians(56 + tilt)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    hd = np.array(rgba(TH.get("handle", "#5c5c5c"))[2::-1], float)
    hl = hd + (255 - hd) * .35

    def put(pts, color):
        q = np.int32([(np.array([ox, oy]) + u * p + v * s) * S for p, s in pts])
        cv2.fillPoly(rgb, [q], tuple(float(k) for k in np.clip(color, 0, 255)))
        cv2.fillPoly(al, [q], 255)
    col = np.array(col, float)
    if tool in ("coal", "chalk"):
        w = (5.2 if tool == "coal" else 9) * sc
        c0 = col * .8 + 18
        put([(0, -w * .5), (4, -w), (105 * sc, -w), (105 * sc, w), (5, w), (1, w * .3)], c0)
        put([(6, -w * .85), (104 * sc, -w * .85), (104 * sc, -w * .35), (6, -w * .35)], c0 + 45)
    elif tool in ("pencil", "pen"):
        w, m = 4.6 * sc, 20 * sc
        put([(m, -w), (270 * sc, -w), (270 * sc, w), (m, w)], hd)
        put([(m, -w * .7), (270 * sc, -w * .7), (270 * sc, -w * .1), (m, -w * .1)], hl)
        put([(0, 0), (m, -w), (m, w)], (150, 186, 214) if tool == "pencil" else (170, 170, 170))
        put([(0, 0), (m * .35, -w * .35), (m * .35, w * .35)], col)
    elif tool in ("rag", "eraser"):
        r = np.random.default_rng(5)
        t = np.linspace(0, 6.283, 22, endpoint=False)
        R = (40 if tool == "rag" else 20) * sc * (1 + (.16 * np.sin(3 * t) + .10 * np.sin(5 * t + 1)) * (tool == "rag"))
        put([(R[0] * .65 + x * math.cos(k), x * math.sin(k)) for x, k in zip(R, t)], (205, 208, 210))
        if tool == "rag":
            for k in range(7):
                b = r.uniform(-1, 1) * 24 * sc
                put([(r.uniform(-4, 8) * sc, b), (r.uniform(40, 58) * sc, b * r.uniform(.2, 1.3)), (r.uniform(40, 58) * sc, b * r.uniform(.2, 1.3) + 4)], (172, 176, 180) if k % 2 else (226, 228, 230))
    elif tool == "knife":
        w = 10 * sc
        put([(0, 0), (16 * sc, -w), (66 * sc, -w * .8), (76 * sc, 0), (66 * sc, w * .8), (16 * sc, w)], (172, 172, 172))
        put([(0, 0), (16 * sc, -w), (66 * sc, -w * .8), (76 * sc, 0)], (212, 212, 212))
        put([(0, 0), (9 * sc, -w * .55), (24 * sc, 0), (9 * sc, w * .55)], col)
        put([(74 * sc, -2.4 * sc), (104 * sc, -2.4 * sc), (104 * sc, 2.4 * sc), (74 * sc, 2.4 * sc)], (116, 116, 116))
        put([(102 * sc, -5 * sc), (130 * sc, -8 * sc), (250 * sc, -6 * sc), (256 * sc, 0), (250 * sc, 6 * sc), (130 * sc, 8 * sc), (102 * sc, 5 * sc)], hd)
        put([(108 * sc, -4 * sc), (246 * sc, -4 * sc), (246 * sc, -1.5 * sc), (108 * sc, -1.5 * sc)], hl)
    else:
        w = float(np.clip(wpx / 2, 2.6, 44))
        f, L = max(w * .72, 3.2 * sc), 12 * sc + w * 1.25
        tw = w * (.25 if tool in ("round", "aqua") else .96)
        put([(0, -tw), (L * .45, -w), (L, -f), (L, f), (L * .45, w), (0, tw)], (110, 110, 110))
        put([(0, -tw), (L * .45, -w), (L * .62, -w * .7), (L * .5, 0), (L * .66, w * .7), (L * .45, w), (0, tw)], col)
        e = L + 24 * sc
        put([(L, -f), (e, -f * .92), (e, f * .92), (L, f)], (158, 158, 158))
        put([(L, -f * .7), (e, -f * .64), (e, -f * .2), (L, -f * .2)], (229, 229, 229))
        g = max(f * .8, 4.4 * sc)
        put([(e, -f * .8), (e + 30 * sc, -g * 1.25), (e + 90 * sc, -g), (e + 250 * sc, -2.2 * sc), (e + 254 * sc, 0), (e + 250 * sc, 2.2 * sc), (e + 90 * sc, g), (e + 30 * sc, g * 1.25), (e, f * .8)], hd)
        put([(e + 4, -f * .5), (e + 30 * sc, -g * .8), (e + 90 * sc, -g * .62), (e + 235 * sc, -1.2 * sc), (e + 90 * sc, -g * .2), (e + 30 * sc, -g * .3)], hl)
    A = cv2.resize(al, (N, N), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    C = cv2.resize(rgb, (N, N), interpolation=cv2.INTER_AREA).astype(np.float32)   # 가장자리는 이미 알파가 곱해진 값
    sh = cv2.GaussianBlur(np.roll(A, (int(11 + 26 * lift), int(7 + 16 * lift)), (0, 1)), (0, 0), 5 + 5 * lift) * .38
    VH, VW = img.shape[:2]
    X, Y = int(round(tx)) - ox, int(round(ty)) - oy
    x0, y0, x1, y1 = max(X, 0), max(Y, 0), min(X + N, VW), min(Y + N, VH)
    if x1 <= x0 or y1 <= y0:
        return
    s = np.s_[y0 - Y:y1 - Y, x0 - X:x1 - X]
    box = img[y0:y1, x0:x1]
    b = box * (1 - sh[s][..., None] * alpha)
    box[:] = np.clip(b * (1 - A[s][..., None] * alpha) + C[s] * alpha + .5, 0, 255).astype(np.uint8)


def encoder(p, w, h):
    return subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p", "-g", "60", "-threads", "4",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-video_track_timescale", "15360", str(p)], stdin=subprocess.PIPE)


def close(*encs):
    for e in encs:
        e.stdin.close()
        assert e.wait() == 0, "인코딩 실패"


def bare():
    """캔버스만 담는 영상의 크기: 긴 변 1920, 짝수. 캔버스보다 크게 늘리지 않는다."""
    c = PLAN["canvases"]["main"]
    s = min(1920 / max(c["w"], c["h"]), c.get("scale", 2.4))
    return int(c["w"] * s) // 2 * 2, int(c["h"] * s) // 2 * 2


def seconds(i):
    n = len(strokes(readlog(KEYS[i])))
    return STAGES[i].get("sec") or round(min(6 + 1.1 * math.log2(1 + n / 40), 16))


def before(i):
    """같은 캔버스의 바로 앞 단계"""
    return next((KEYS[j] for j in range(i - 1, -1, -1) if CV[j] == CV[i]), None)


def shoot(key, only=None):
    t0, i = time.time(), KEYS.index(key)
    c, log = easel(CV[i], before(i)), readlog(key)
    cxy = np.array([c.w / 2, c.h / 2, 0.])
    past = sum(len(strokes(readlog(k))) for k in KEYS[:i])
    F, main = int(seconds(i) * FPS), CV[i] == "main"
    G, end = F - TAIL, main and i == max(j for j, v in enumerate(CV) if v == "main")   # 마지막 TAIL 프레임은 물러나서 전체를 본다
    # 일감: 획마다 (손을 옮기는 시간 + 획 길이)
    recs, secs, cams, dry = [], [], [(c.w / 2, c.h / 2, 1.)], []
    for r in log:
        if r[0] == "s":
            recs.append(r)
            secs.append(len(cams) - 1)
        elif r[0] == "cam":
            if recs or len(cams) > 1:
                cams.append(tuple(r[1:]))
            else:
                cams[0] = tuple(r[1:])
        elif r[0] == "dry":
            dry.append((len(recs), r[1]))
    n, secs = len(recs), np.array(secs)
    assert n, f"{key}: 획이 없다"
    road = [sweep(r[2], r[3], r[6].get("dir", TOOL["area"]["dir"]))[0] if r[1] == "area" else r[2] for r in recs]
    st, en = np.array([q[0] for q in road]) * c.k, np.array([q[-1] for q in road]) * c.k
    ln = np.array([max(np.hypot(*np.diff(q, axis=0).T).sum() * c.k, 2) for q in road])
    go = 34 + .22 * np.hypot(*(st - np.vstack([st[:1], en[:-1]])).T)
    U, used = go + ln, np.unique(secs)
    su = np.array([U[secs == s].sum() for s in used])
    share = np.array(STAGES[i].get("share") or su ** .72, float)
    assert len(share) == len(used), f"{key}: share는 {len(used)}개여야 한다"
    scale = np.zeros(len(cams))
    scale[used] = share / share.sum() / su
    W = np.r_[0, np.cumsum(U * scale[secs])]
    W /= W[-1]                                                                   # W[j]: j번째 획이 시작되는 때(0~1)
    t = np.linspace(0, 1, 2001)
    v = (.05 + sm(t / .30)) * (.22 + sm((1 - t) / .14)) if n > 200 else (.35 + sm(t / .2)) * (.5 + sm((1 - t) / .1))
    E = np.cumsum(v)
    E = (E - E[0]) / (E[-1] - E[0])
    bg, box = backdrop(), fit(CV[i])
    P, _ = panel(i, log)
    # 캔버스가 바뀌는 자리(와 첫 장면)는 앞 화면에서 스며들게 한다
    ghost = None
    if i == 0:
        ghost = bg.copy()
    elif CV[i - 1] != CV[i]:
        b = fit(CV[i - 1])
        ghost = onwall(bg, view(easel(CV[i - 1], KEYS[i - 1]), *PLANXY(CV[i - 1]), 1, *b[2:])[0], b)
    wall = onwall(bg, None, box)
    BW, BH = bare()
    enc = benc = None
    if not only:
        enc = encoder(OUT / f"n_{key}.mp4", FW, FH)
        benc = encoder(OUT / f"c_{key}.mp4", BW, BH) if main else None
    cam, vel, hold = cxy.copy(), np.zeros(3), None
    j, cur, done, di = 0, None, 0, 0
    tip, tcol, tw, alpha, lift, tilt, last, full = None, np.array([80, 80, 80.]), 8, 0., 1., 0., None, None

    def finish(upto):
        """upto번째 획까지 마저 칠한다"""
        nonlocal j, cur, done, di
        if cur is not None and j < upto:
            c.run(cur, done, cur["n"])
            j += 1
            cur, done = None, 0
            while di < len(dry) and dry[di][0] == j and j < n:
                c.dry(dry[di][1])
                di += 1
        while j < upto:
            stop = min([upto] + [k for k, _ in dry[di:] if k > j])
            c.todo += recs[j:stop]
            j = stop
            c.flush()
            while di < len(dry) and dry[di][0] == j and j < n:
                c.dry(dry[di][1])
                di += 1
    while di < len(dry) and dry[di][0] == 0:                                     # 첫 획보다 먼저 말린 경우
        c.dry(dry[di][1])
        di += 1
    for f in range(F):
        # ── 칠하기
        p = float(np.interp(min((f + 1) / G, 1), t, E))
        m = min(int(np.searchsorted(W, p, "right") - 1), n) if f + 1 < G else n
        k = max(m - j, 0)
        finish(m)
        air = 0.
        if m < n and f < G:
            q = (p - W[m]) / max(W[m + 1] - W[m], 1e-12) * U[m]
            if q < go[m]:
                a_ = en[m - 1] if m else st[0]
                target = a_ + (st[m] - a_) * sm(q / go[m])
                air = math.sin(math.pi * q / go[m])
            else:
                if cur is None:
                    cur, done = c.prepare(recs[m]), 0
                e = min(int((q - go[m]) / ln[m] * cur["n"]) + 1, cur["n"] - 1)
                if e > done:
                    c.run(cur, done, e)
                    done = e
                target = np.array([cur["X"][done], cur["Y"][done]])
            r = recs[m]
        else:
            target = en[-1] + (np.array([c.w * .17, c.h * .33]) * c.k * sm((f - G) / 30) if f >= G else 0)
            r = recs[-1]
        tool, tw = r[1], tw + (r[3] - tw) * (1 if k < 2 else .25)
        newc = np.array([150, 160, 170.]) if tool == "mop" else to8(np.array(r[4])).astype(float)
        tcol = newc if k < 2 else tcol * .6 + newc * .4
        new = target if tip is None else tip + (target - tip) * (1 if k < 2 else .42)
        dx = 0 if tip is None else float(new[0] - tip[0])
        tip = np.array(new, float)
        tilt += (np.clip(dx * .25, -9, 9) - tilt) * .15
        lift += ((air * .9 if k < 2 else .12) - lift) * .5
        alpha = min(alpha + .12, 1) if f < G else max(alpha - .05, 0)
        # ── 카메라
        if f < G:
            g = cams[secs[min(m, n - 1)]]
            vel += (9 * (np.array([g[0], g[1], math.log(min(max(g[2], 1), 3.7))]) - cam) - 6 * vel) / FPS
            cam += vel / FPS
        else:
            hold = cam.copy() if hold is None else hold
            cam = hold + (cxy - hold) * float(sm((f - G + 1) / (TAIL - 8)))
        if only is not None and f not in only:
            continue
        # ── 해설판
        if last is None or f < F - 7:
            last = view(c, cam[0], cam[1], math.exp(max(cam[2], 0)), *box[2:])
        V, (vx, vy, vs) = last
        V = V.copy()
        if alpha > 0:
            sprite(V, (tip[0] / c.k - vx) * vs, (tip[1] / c.k - vy) * vs, tool, tw * vs, tcol, .9 * math.exp(cam[2]) ** .45, alpha, lift, tilt)
        im = wall.copy()
        im[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = V
        lay(im, P, min((f + 1) / 14, 1, (F - f) / 9), PANEL[0], PANEL[1])
        C_, at_ = counter(i, past + j, (f + 1) / F)
        lay(im, C_, 1., *at_)
        if ghost is not None and f < 18:
            im = cv2.addWeighted(im, (f + 1) / 19, ghost, 1 - (f + 1) / 19, 0)
        # ── 캔버스만: 카메라를 고정하고 전체를 담는다
        B = None
        if main and (f < G + 20 or end):
            if full is None or f <= G:
                full = cv2.resize(c.look(), (BW, BH), interpolation=cv2.INTER_AREA)
            B = full.copy()
            if alpha > 0 and PLAN.get("canvas_tool", True):
                sprite(B, tip[0] / c.k * BW / c.w, tip[1] / c.k * BH / c.h, tool, tw * BW / c.w, tcol, .9 * min(BW, BH) / 960, alpha, lift, tilt)
        if only:
            imwrite(HERE / "work" / f"f_{key}_{f}.jpg", im)
            if B is not None:
                imwrite(HERE / "work" / f"f_{key}_{f}_canvas.jpg", B)
        else:
            enc.stdin.write(im.tobytes())
            if B is not None:
                benc.stdin.write(B.tobytes())
    if i == len(KEYS) - 1 and not only:
        imwrite(OUT / "end.png", im)
    if benc and end:
        for _ in range(HOLD):
            benc.stdin.write(full.tobytes())
    while di < len(dry):
        c.dry(dry[di][1])
        di += 1
    if not only:
        close(*[e for e in (enc, benc) if e])
    z = np.load(HERE / "work" / f"{key}.npz")
    same = j == n and all(np.array_equal(getattr(c, q), z[q]) for q in "CHM")
    print(f"{key}: 획 {n}, {F}프레임, 저장본과 {'일치' if same else '불일치!'}, {time.time() - t0:.1f}초", flush=True)
    assert same, f"{key}: 재생한 화면이 저장본과 다르다"


def PLANXY(name):
    c = PLAN["canvases"][name]
    return c["w"] / 2, c["h"] / 2


# ───────────────────────── 여는 장면과 맺는 장면 ─────────────────────────
def card(cd):
    """글 카드 한 장. lines: [{text, size, role(ink|dim|accent), font(title|body), gap}]. x, y를 주면 그 자리에 놓는다."""
    al = cd.get("align", "center")

    def draw(d):
        ls = [(l, font(l.get("font", "body"), l.get("size", 30)), s) for l in cd.get("lines", [])
              for s in wrap(l["text"], font(l.get("font", "body"), l.get("size", 30)), cd.get("width", 1400))]
        y = cd.get("y", FH / 2 - sum(l.get("size", 30) * 1.55 + l.get("gap", 0) for l, _, _ in ls) / 2)
        x = cd.get("x", FW / 2 if al == "center" else 160)
        for l, f, s in ls:
            y += l.get("gap", 0)
            d.text((x, y), s, font=f, fill=ROLE[l.get("role", "ink")], anchor="ma" if al == "center" else "la")
            y += l.get("size", 30) * 1.55
        cd["_bottom"] = y
    return layer(draw)


def intro(only=None):
    cards = PLAN.get("intro", [])
    enc = None if only else encoder(OUT / "n_intro.mp4", FW, FH)
    f, prev = 0, backdrop()
    for cd in cards:
        bg, T, N = backdrop(cd.get("backdrop")), card(cd), int(cd.get("sec", 4) * FPS)
        for q in range(N):
            f += 1
            if only and f - 1 not in only:
                continue
            im = cv2.addWeighted(bg, min((q + 1) / 15, 1), prev, 1 - min((q + 1) / 15, 1), 0)
            lay(im, T, float(np.clip(min((q - 6) / 15, (N - 1 - q) / 13), 0, 1)))
            imwrite(HERE / "work" / f"f_intro_{f - 1}.jpg", im) if only else enc.stdin.write(im.tobytes())
        prev = bg
    if enc:
        base = backdrop()
        for q in range(12):                                                      # 본편 배경으로 돌아온다
            enc.stdin.write(cv2.addWeighted(base, (q + 1) / 12, prev, 1 - (q + 1) / 12, 0).tobytes())
        close(enc)


def outro(only=None):
    """완성작을 가까이에서 훑고, 마지막에 전체를 본다. outro: {closeups: [[[x,y,배율],[x,y,배율]], ...], lines, sec}"""
    o = PLAN.get("outro", {})
    c = easel("main", [k for k, v in zip(KEYS, CV) if v == "main"][-1])
    L, bg, shots = c.look(), backdrop(), o.get("closeups", [])
    H, W = L.shape[:2]
    cover = max(FW / W, FH / H)

    def crop(cx, cy, z):
        s = cover * max(z, 1)
        w, h = FW / s, FH / s
        x0, y0 = np.clip(cx * c.k - w / 2, 0, W - w), np.clip(cy * c.k - h / 2, 0, H - h)
        return cv2.warpAffine(L, np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]]), (FW, FH), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    fin = onwall(bg, cv2.resize(L, SLOT[2:], interpolation=cv2.INTER_AREA), SLOT)
    x, y, w, h = PANEL

    def words(d):
        yy = y if SIDE == "bottom" else 330
        for l in o.get("lines", []):
            f = font(l.get("font", "body"), l.get("size", 24))
            yy += l.get("gap", 0)
            for s in wrap(l["text"], f, w):
                d.text((x, yy), s, font=f, fill=ROLE[l.get("role", "ink")])
                yy += l.get("size", 24) * 1.5
        o["_bottom"] = yy
    T, N, X, last = layer(words), 78, 14, int(o.get("sec", 6) * FPS)
    F = N * len(shots) + last
    prev = imread("work/film/end.png") if (OUT / "end.png").exists() else fin
    enc = None if only else encoder(OUT / "n_outro.mp4", FW, FH)

    def shot(k, q):
        if k < 0:
            return prev
        if k == len(shots):
            im = fin.copy()
            lay(im, T, min(max((q - 12) / 20, 0), 1))
            return im
        a, b = np.array(shots[k], float)
        return crop(*(a + (b - a) * sm(q / (N + X))))
    for f in range(F):
        if only and f not in only:
            continue
        k = min(f // N, len(shots))
        q = f - k * N
        im = shot(k, q)
        if q < X:
            im = cv2.addWeighted(im, (q + 1) / (X + 1), shot(k - 1, q + N), 1 - (q + 1) / (X + 1), 0)
        imwrite(HERE / "work" / f"f_outro_{f}.jpg", im) if only else enc.stdin.write(im.tobytes())
    if enc:
        close(enc)


# ───────────────────────── 점검과 마무리 ─────────────────────────
def check():
    bad = []

    def lum(p):
        v = np.asarray(p, float) / 255
        return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4) @ np.array([.0722, .7152, .2126])

    def contrast(where, bg, T, need=4.5):
        """글자가 놓인 자리의 배경과 견준다. 배경이 얼룩져 있으면 가장 불리한 5%를 본다."""
        on = T[..., 3] > 200
        for nm, col in ROLE.items():
            m = on & (np.abs(T[..., :3] - col[:3]).sum(-1) < 6)
            if m.sum() < 40:
                continue
            a, b = lum(col[2::-1]), lum(bg[cv2.dilate(m.astype(np.uint8), np.ones((9, 9))) > 0])
            r = float(np.percentile((np.maximum(a, b) + .05) / (np.minimum(a, b) + .05), 5))
            if r < need:
                bad.append(f"{where}: {nm} 글자와 배경의 대비 {r:.1f} (필요 {need})")

    def glyphs(where, kind, text):
        f = font(kind, 40)
        void = bytes(f.getmask("\U0010fffe"))
        miss = {ch for ch in text if not ch.isspace() and bytes(f.getmask(ch)) == void}
        if miss:
            bad.append(f"{where}: {TH['font_' + kind]}에 없는 글자 {''.join(sorted(miss))}")
    bg = backdrop()
    x, y, w, h = PANEL
    assert "main" in CV, "main 캔버스에 그린 단계가 없다"
    for i, s in enumerate(STAGES):
        if not (HERE / "work" / f"{s['key']}.log").exists():
            bad.append(f"{s['key']}: 저장된 단계가 없다")
            continue
        P, over = panel(i, readlog(s["key"]))
        if over:
            bad.append(f"{s['key']}: 제목이나 설명이 자리를 넘친다")
        contrast(s["key"], bg[y:y + h, x:x + w], P)
        glyphs(s["key"], "title", s["title"] + "0123456789,")
        glyphs(s["key"], "body", s["body"] + "".join(LABEL.values()))
    for n, cd in enumerate(PLAN.get("intro", [])):
        T = card(cd)
        contrast(f"intro {n + 1}", backdrop(cd.get("backdrop")), T)
        if cd["_bottom"] > FH - 30:
            bad.append(f"intro {n + 1}: 글이 화면을 넘친다")
    for l in [l for cd in PLAN.get("intro", []) for l in cd.get("lines", [])] + PLAN.get("outro", {}).get("lines", []):
        glyphs("intro/outro", l.get("font", "body"), l["text"])
    print("\n".join(bad) or f"plan.json 이상 없음 (글 자리: {SIDE}, 캔버스 영상 {bare()[0]}x{bare()[1]}, 약 {sum(seconds(i) for i in range(len(KEYS)))}초 + 여닫는 장면)")
    return not bad


def sheet(p, name, want):
    """이어 붙인 영상을 처음부터 끝까지 읽어 프레임 수를 세고, 고르게 뽑은 화면을 한 장에 모은다."""
    v, n, got, im = cv2.VideoCapture(str(p)), 0, [], None
    pick = set(np.linspace(5, want - 5, 20).astype(int))
    while v.grab():
        if n in pick or n >= want - 1:
            im = v.retrieve()[1]
            if n in pick:
                got.append(cv2.resize(im, (480, round(480 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA))
        n += 1
    got += [np.zeros_like(got[0])] * (-len(got) % 4)
    imwrite(HERE / "work" / f"sheet_{name}.jpg", np.vstack([np.hstack(got[k:k + 4]) for k in range(0, len(got), 4)]))
    assert n == want, f"{p.name}: {n}프레임, {want}이어야 한다"
    return im


def everything():
    t = time.time()
    if not check():
        sys.exit("plan.json을 고친 뒤 다시 찍는다")
    go = lambda k: subprocess.run([sys.executable, "-m", "film", k], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    jobs = sorted(KEYS, key=lambda k: -seconds(KEYS.index(k))) + (["intro"] if PLAN.get("intro") else [])
    with ThreadPoolExecutor(max(1, min(6, (os.cpu_count() or 4) // 3))) as ex:   # 메모리: 한 일꾼이 약 1GB
        res = list(ex.map(go, jobs))
    jobs.append("outro")
    res.append(go("outro"))
    print("".join(r.stdout for r in res).strip())
    bad = [(k, r.stderr[-900:]) for k, r in zip(jobs, res) if r.returncode]
    assert not bad, "\n".join(f"{k}: {e}" for k, e in bad)
    main = [i for i, v in enumerate(CV) if v == "main"]
    F = [int(seconds(i) * FPS) for i in range(len(KEYS))]
    n_in = sum(int(cd.get("sec", 4) * FPS) for cd in PLAN["intro"]) + 12 if PLAN.get("intro") else 0
    o = PLAN.get("outro", {})
    films = {"narrated": (["n_intro"] * bool(n_in) + [f"n_{k}" for k in KEYS] + ["n_outro"], n_in + sum(F) + 78 * len(o.get("closeups", [])) + int(o.get("sec", 6) * FPS)),
             "canvas": ([f"c_{KEYS[i]}" for i in main], sum(F[i] - TAIL + 20 for i in main) + TAIL - 20 + HOLD)}
    done = cv2.resize(easel("main", KEYS[main[-1]]).look(), bare(), interpolation=cv2.INTER_AREA)
    for name, (segs, want) in films.items():
        (OUT / f"{name}.ffconcat").write_text("ffconcat version 1.0\n" + "".join(f"file '{s}.mp4'\n" for s in segs), encoding="utf-8")
        subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{name}.ffconcat", "-c", "copy", "-movflags", "+faststart", f"{name}.mp4"], check=True, cwd=OUT)
        last = sheet(OUT / f"{name}.mp4", name, want)
        diff = f", 마지막 화면과 완성작의 차이 {np.abs(last.astype(int) - done).mean():.1f}/255" if name == "canvas" else ""
        print(f"{name}.mp4 {want / FPS:.0f}초, {(OUT / f'{name}.mp4').stat().st_size / 1e6:.0f}MB{diff}")
    print(f"전체 {time.time() - t:.0f}초. work/sheet_canvas.jpg, work/sheet_narrated.jpg를 눈으로 확인할 것")


if __name__ == "__main__":
    a = sys.argv[1]
    only = {int(v) for v in sys.argv[2].split(",")} if len(sys.argv) > 2 else None
    if a == "all":
        everything()
    elif a == "check":
        sys.exit(not check())
    elif a in ("intro", "outro"):
        globals()[a](only)
    else:
        shoot(a, only)
