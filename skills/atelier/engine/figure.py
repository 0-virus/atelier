"""자리 잡기: 관절로 이어진 인물 뼈대, 기본 입체, 둘을 같은 눈으로 보는 카메라, 채색 전 검사.

그림 엔진(atelier.py)과 따로 돈다. numpy만 쓰고, 검사 그림을 저장할 때만 Pillow를 쓴다.
여기서 나온 선은 밑그림의 안내선이다. 캔버스에 남기려면 Scene.trace나 c.stroke로 직접 긋는다(그래야 획 기록에 남는다).

단위는 cm다. 바닥은 y=0이고 y는 위, x는 오른쪽, z는 앞(기본 카메라 쪽)이다.
인물의 왼쪽(l_)은 인물이 카메라를 보고 섰을 때 화면 오른쪽에 온다. 각도는 도(°)다.
"""
import json, math
from pathlib import Path
import numpy as np

__all__ = ["Camera", "Figure", "Box", "Cylinder", "Lathe", "Group", "Scene",
           "bowl", "cup", "bottle", "table", "chair", "umbrella", "clip", "POSES", "LIMITS"]


# ───────────────────────── 회전 ─────────────────────────
def _r(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rot(v, deg):
    """축 v를 중심으로 deg만큼 돌리는 행렬(로드리게스)"""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12 or abs(deg) < 1e-12:
        return np.eye(3)
    x, y, z = v / n
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = math.radians(deg)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


_M = np.diag([-1., 1., 1.])          # 왼쪽 관절의 회전을 오른쪽으로 비춘다: R_오른쪽 = M R_왼쪽 M


def _spine(bend, turn, side):
    """bend: 앞으로 숙임(+), 뒤로 젖힘(-) / turn: 인물의 왼쪽으로 돌림(+) / side: 인물의 왼쪽으로 기울임(+)"""
    return _r("y", turn) @ _r("z", -side) @ _r("x", bend)


def _swing(raise_, toward, twist):
    """어깨, 고관절. 늘어뜨린 팔다리를 toward 쪽으로 raise만큼 든다.
    toward: 0 앞, 90 바깥, -90 몸 안쪽(가로질러), 180 뒤. raise: 0 아래로 늘어뜨림, 90 수평, 180 위. twist: 바깥으로 돌림(+)"""
    t = math.radians(toward)
    axis = np.array([-math.cos(t), 0., math.sin(t)])        # (0,-1,0) x (sin t, 0, cos t)
    return _rot(axis, raise_) @ _r("y", twist)


# 관절이 움직이는 범위. 해부학 표준 운동 범위(AAOS 등 정형외과 표)를 그림에 쓰기 좋게 둥글린 값이다.
LIMITS = dict(
    pelvis=[(-30, 30), (-45, 45), (-20, 20)],     # (bend, turn, side): 골반 자체의 기울기. 몸 전체 방향은 facing
    waist=[(-20, 50), (-25, 25), (-20, 20)],
    chest=[(-15, 35), (-25, 25), (-15, 15)],
    neck=[(-45, 45), (-60, 60), (-30, 30)],
    head=[(-25, 25), (-20, 20), (-15, 15)],
    clav=[(-10, 35), (-20, 25)],                  # (up 으쓱, forward 어깨를 앞으로)
    shoulder=[(0, 180), (-180, 180), (-70, 90)],  # (raise, toward, twist). raise의 상한은 toward에 따라 SWING_MAX
    elbow=[(0, 150), (-90, 80)],                  # (bend, roll: 손바닥을 아래로 + / 위로 -)
    wrist=[(-70, 80), (-30, 20)],                 # (bend: 손바닥 쪽으로 +, side: 엄지 쪽으로 +)
    hip=[(0, 125), (-180, 180), (-40, 45)],
    knee=[(0, 140)],
    ankle=[(-50, 25)],                            # 발끝을 들면 +, 펴면(까치발) -
    hand=[(0, 1)], thumb=[(0, 1)])                # 쥔 정도 0 폄 ~ 1 주먹
SWING_MAX = dict(  # toward 방향별로 raise의 상한
    shoulder=([-180, -90, -45, 0, 90, 135, 180], [60, 110, 150, 180, 180, 120, 60]),
    hip=([-180, -90, -45, 0, 45, 90, 135, 180], [25, 30, 70, 125, 90, 45, 30, 25]))


def _kind(name):
    return name[2:] if name[:2] in ("l_", "r_") else name


# ───────────────────────── 카메라 ─────────────────────────
class Camera:
    """핀홀 카메라. 캔버스 좌표(w x h 단위)로 투영한다.
    eye: 눈의 자리(cm), look: 바라보는 점, lens: 35mm 판 기준 초점거리(mm, 긴 변이 36mm),
    shift: 렌즈 이동(캔버스 단위). 카메라를 기울이지 않고 지평선만 올리거나 내릴 때 쓴다. 세로선이 곧게 선다."""

    def __init__(s, w, h, eye=(0, 150, 600), look=(0, 90, 0), lens=50, shift=(0, 0), up=(0, 1, 0)):
        s.w, s.h, s.lens, s.shift = float(w), float(h), float(lens), tuple(map(float, shift))
        s.eye, s.target, s.up0 = np.array(eye, float), np.array(look, float), np.array(up, float)
        f = s.target - s.eye
        s.f = f / np.linalg.norm(f)
        r = np.cross(s.f, s.up0)
        s.r = r / np.linalg.norm(r)
        s.u = np.cross(s.r, s.f)
        s.F = s.lens / 36 * max(s.w, s.h)
        s.cx, s.cy = s.w / 2 + s.shift[0], s.h / 2 + s.shift[1]

    def args(s):
        return dict(eye=s.eye.tolist(), look=s.target.tolist(), lens=s.lens, shift=list(s.shift), up=s.up0.tolist())

    def depth(s, P):
        return (np.asarray(P, float) - s.eye) @ s.f

    def project(s, P):
        """(…, 3) cm -> (…, 2) 캔버스 좌표. 카메라 뒤의 점은 nan"""
        d = np.asarray(P, float) - s.eye
        z = d @ s.f
        zz = np.where(z > 1, z, np.nan)
        return np.stack([s.cx + s.F * (d @ s.r) / zz, s.cy - s.F * (d @ s.u) / zz], -1)

    def scale(s, P):
        """그 점에서 1cm가 캔버스에서 몇 단위인가"""
        return s.F / np.maximum(s.depth(P), 1)

    def facing(s, P, n):
        """면의 법선 n이 카메라 쪽을 보는가"""
        return ((np.asarray(P, float) - s.eye) * n).sum(-1) < 0

    def vanish(s, direction):
        """그 방향으로 뻗은 평행선들이 모이는 점(소실점). 화면과 나란하면 None"""
        d = np.asarray(direction, float)
        z = d @ s.f
        if abs(z) < 1e-9:
            return None
        return (s.cx + s.F * (d @ s.r) / z, s.cy - s.F * (d @ s.u) / z)

    def horizon(s):
        """지평선(눈높이)의 y. 카메라가 위나 아래를 곧장 보면 None"""
        h = np.array([s.f[0], 0, s.f[2]])
        if np.linalg.norm(h) < 1e-6:
            return None
        return s.vanish(h)[1]


# ───────────────────────── 볼록한 덩어리 ─────────────────────────
def _fib(n):
    i = np.arange(n) + .5
    phi, th = np.arccos(1 - 2 * i / n), math.pi * (1 + 5 ** .5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)]


_SPH = _fib(48)


def _hull(p):
    """2D 볼록 껍질(시계 반대 방향)"""
    p = p[np.isfinite(p).all(1)]
    if len(p) < 3:
        return p
    p = np.unique(np.round(p, 4), axis=0)
    if len(p) < 3:
        return p
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in p[::-1]:
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return np.array(lo[:-1] + hi[:-1])


class _Part:
    """볼록한 덩어리 하나. pts: 겉면의 점들(cm)"""

    def __init__(s, name, pts, item, kind="body", covers=()):
        s.name, s.pts, s.item, s.kind, s.covers = name, np.asarray(pts, float), item, kind, tuple(covers)

    def outline(s, cam):
        return _hull(cam.project(s.pts))

    def depth(s, cam):
        return float(np.nanmean(cam.depth(s.pts)))


def _blob(spheres):
    """구 여러 개를 감싼 덩어리(캡슐 등)의 겉점"""
    return np.vstack([np.asarray(c, float) + _SPH * r for c, r in spheres])


def _ellipsoid(c, R, semi):
    return np.asarray(c, float) + (_SPH * semi) @ R.T


# ───────────────────────── 인물 ─────────────────────────
JOINTS = [("pelvis", None), ("waist", "pelvis"), ("chest", "waist"), ("neck", "chest"), ("head", "neck")]
for _s in "lr":
    JOINTS += [(f"{_s}_clav", "chest"), (f"{_s}_shoulder", f"{_s}_clav"), (f"{_s}_elbow", f"{_s}_shoulder"), (f"{_s}_wrist", f"{_s}_elbow")]
for _s in "lr":
    JOINTS += [(f"{_s}_hip", "pelvis"), (f"{_s}_knee", f"{_s}_hip"), (f"{_s}_ankle", f"{_s}_knee")]
PARENT = dict(JOINTS)
ANGLE_KEYS = [j for j, _ in JOINTS] + ["l_hand", "r_hand", "l_thumb", "r_thumb"]

POSES = dict(  # 출발점이 되는 자세. pose()로 고른 뒤 set()으로 고친다
    stand=dict(l_shoulder=(6, 90, 0), r_shoulder=(6, 90, 0), l_elbow=8, r_elbow=8, l_hand=.25, r_hand=.25),
    contrapposto=dict(pelvis=(0, 0, -6), chest=(0, 0, 5), neck=(0, 0, 3), l_hip=(10, 30, 5), l_knee=18, l_ankle=-8, r_hip=(2, 90, 0),
                      l_shoulder=(6, 90, 0), r_shoulder=(10, 60, 0), l_elbow=10, r_elbow=25, l_hand=.3, r_hand=.3),
    walk=dict(l_hip=(25, 0, 0), l_knee=10, l_ankle=5, r_hip=(15, 180, 0), r_knee=25, r_ankle=-15,
              l_shoulder=(18, 180, 0), r_shoulder=(22, 0, 0), l_elbow=12, r_elbow=25, chest=(3, 6, 0), l_hand=.3, r_hand=.3),
    sit=dict(l_hip=(88, 5, 0), r_hip=(88, 5, 0), l_knee=88, r_knee=88, waist=(6, 0, 0), chest=(4, 0, 0), neck=(6, 0, 0),
             l_shoulder=(28, 10, 0), r_shoulder=(28, 10, 0), l_elbow=(58, 60), r_elbow=(58, 60), l_hand=.35, r_hand=.35),
    reach=dict(r_shoulder=(85, 5, 0), r_elbow=8, chest=(5, -12, 0), waist=(6, -5, 0), l_shoulder=(10, 70, 0), l_elbow=15,
               l_hip=(3, 0, 0), r_hip=(8, 180, 0), r_knee=6, l_hand=.3, r_hand=.1))


class Figure:
    """관절로 이어진 사람 뼈대(3D). 관절 각도로 자세를 정하면 위치는 뼈대가 계산한다. 그래서 목은 늘 머리와 어깨에 붙어 있다.

    height: 키(cm), heads: 등신(키를 머리 길이로 나눈 값. 사실적인 성인 7~7.7, 이상화 8, 어린이 5~6, 만화 2~4),
    build: 몸의 굵기, shoulders, hips: 어깨와 골반의 너비 배율. at=(x, z): 서 있는 자리, facing: 몸이 향한 방향(0이면 +z, 90이면 +x).
    비율은 드릴리스·콘티니의 인체 분절 비율(키에 대한 비)을 따른다. 기본 7.5등신은 사실적인 성인이다."""

    def __init__(s, height=170, heads=7.5, build=1., shoulders=1., hips=1., at=(0, 0), facing=0, name="figure"):
        s.name, s.height, s.heads, s.build, s.shoulders, s.hips = name, float(height), float(heads), float(build), float(shoulders), float(hips)
        s.facing = float(facing)
        s.A, s.notes, s.cloth, s.hairdo, s.eyes = {}, {}, None, None, "closed"
        g = 1 / (.13 * s.heads)                         # 머리 배율(7.69등신이 1)
        b = (1 - .115 * g) / .885                       # 몸 배율: 정수리가 정확히 height에 오게 한다
        s.b, s.g = s.height * b, s.height * g           # 몸, 머리의 단위 길이(cm)
        s.root = np.array([float(at[0]), .55 * s.b, float(at[1])])
        s._cache = None
        B, sh, hp = s.b, s.shoulders, s.hips
        s.OFF = dict(pelvis=(0, 0, 0), waist=(0, .04 * B, 0), chest=(0, .12 * B, 0), neck=(0, .115 * B, -.01 * B), head=(0, .06 * B, .01 * B),
                     l_clav=(.02 * B * sh, .10 * B, .01 * B), l_shoulder=(.08 * B * sh, .008 * B, -.015 * B), l_elbow=(0, -.186 * B, 0),
                     l_wrist=(0, -.146 * B, 0), l_hip=(.05 * B * hp, -.03 * B, 0), l_knee=(0, -.235 * B, 0), l_ankle=(0, -.246 * B, 0))
        for k in list(s.OFF):
            if k.startswith("l_"):
                x, y, z = s.OFF[k]
                s.OFF["r_" + k[2:]] = (-x, y, z)
        s.OFF = {k: np.array(v, float) for k, v in s.OFF.items()}

    # ── 자세
    def pose(s, name):
        """POSES의 자세로 시작한다(이미 정한 각도는 지운다)"""
        s.A, s.notes = {}, {}
        return s.set(**POSES[name])

    def set(s, **angles):
        """관절 각도를 정한다. 예: set(neck=(10, 30, 0), l_shoulder=(80, 20, 0), l_elbow=45, r_knee=30).
        범위를 넘는 값은 잘라 쓰고 notes에 남긴다. 정하지 않은 관절은 그대로 둔다."""
        for k, v in angles.items():
            if k not in ANGLE_KEYS:
                raise KeyError(f"관절 이름이 아니다: {k}. 쓸 수 있는 이름: {', '.join(ANGLE_KEYS)}")
            kind = _kind(k)
            lim = LIMITS[kind]
            v = [float(x) for x in (np.atleast_1d(v))]
            v = (v + [0.] * len(lim))[:len(lim)]
            out = []
            for i, (x, (lo, hi)) in enumerate(zip(v, lim)):
                if kind in ("shoulder", "hip") and i == 1:
                    x = (x + 180) % 360 - 180
                if kind in ("shoulder", "hip") and i == 0:
                    hi = float(np.interp((v[1] + 180) % 360 - 180, *SWING_MAX[kind]))
                out.append(min(max(x, lo), hi))
            if any(abs((a - b + 180) % 360 - 180) > .05 for a, b in zip(out, v)):
                s.notes[k] = f"{s.name}.{k}: {tuple(round(x, 1) for x in v)} -> 관절 범위를 넘어 {tuple(round(x, 1) for x in out)}로 줄였다"
            else:
                s.notes.pop(k, None)
            s.A[k] = tuple(out)
        s._cache = None
        return s

    HANDS = dict(  # 손 모양: (손가락을 쥔 정도, 엄지를 쥔 정도, 손목 굽힘, 손바닥을 아래로 돌림(None이면 그대로))
        open=(0, 0, 0, None), relax=(.3, .2, 0, None), hold=(.8, .6, 0, None), grip=(.9, .85, 0, None), fist=(1, 1, 0, None),
        type=(.35, .15, -15, 80), rest=(.12, .1, -5, 80), pocket=(.5, .4, 10, None))

    def hand(s, side, shape):
        """손 모양을 고른다. side: l r, shape: open relax hold(가방 손잡이) grip(우산대, 막대) fist type(자판 위) rest(탁자에 얹음) pocket.
        type과 rest는 손바닥이 아래를 보게 팔뚝도 돌린다. reach보다 먼저 부르면 그 손목 각도로 뻗는다."""
        curl, th, wb, roll = s.HANDS[shape]
        kw = {f"{side}_hand": curl, f"{side}_thumb": th, f"{side}_wrist": (wb, s.A.get(f"{side}_wrist", (0, 0))[1])}
        if roll is not None:
            kw[f"{side}_elbow"] = (s.A.get(f"{side}_elbow", (0, 0))[0], roll)
        return s.set(**kw)

    def place(s, at=None, facing=None, y=None):
        """자리와 방향을 옮긴다. at=(x, z)"""
        if at is not None:
            s.root[0], s.root[2] = float(at[0]), float(at[1])
        if facing is not None:
            s.facing = float(facing)
        if y is not None:
            s.root[1] = float(y)
        s._cache = None
        return s

    def _local(s, j):
        kind, a = _kind(j), s.A.get(j)
        if j == "pelvis":
            R = _r("y", s.facing) @ _spine(*(a or (0, 0, 0)))
        elif a is None and kind not in ("elbow", "wrist"):
            return np.eye(3)
        elif kind in ("waist", "chest", "neck", "head"):
            R = _spine(*a)
        elif kind == "clav":
            R = _r("z", a[0]) @ _r("y", -a[1])
        elif kind in ("shoulder", "hip"):
            R = _swing(*a)
        elif kind == "elbow":
            a = a or (0, 0)
            R = _r("x", -a[0]) @ _r("y", -a[1])
        elif kind == "wrist":
            a = a or (0, 0)
            R = _r("z", -a[0]) @ _r("x", -a[1])
        elif kind == "knee":
            R = _r("x", a[0])
        elif kind == "ankle":
            R = _r("x", -a[0])
        else:
            return np.eye(3)
        return _M @ R @ _M if j.startswith("r_") and j != "pelvis" else R

    def joints(s):
        """{관절: (자리 cm, 회전 행렬)}"""
        if s._cache is None:
            J = {}
            for j, p in JOINTS:
                if p is None:
                    J[j] = (s.root.copy(), s._local(j))
                else:
                    P, R = J[p]
                    J[j] = (P + R @ s.OFF[j], R @ s._local(j))
            s._cache = J
        return s._cache

    def _head(s):
        P, R = s.joints()["head"]
        G = s.g
        semi = np.array([.047, .065, .058]) * G
        return P + R @ (np.array([0, .05, .012]) * G), R, semi

    def _hand(s, side):
        """손바닥 상자와 손가락 선(cm). 손바닥은 몸 안쪽을 보고, 엄지는 앞쪽이다."""
        P, R = s.joints()[f"{side}_wrist"]
        B = s.b
        m = np.diag([-1., 1, 1]) if side == "r" else np.eye(3)
        L = lambda v: P + R @ (m @ np.asarray(v, float))
        palm = [L((x, y, z)) for x in (-.012 * B, .012 * B) for y in (0, -.058 * B) for z in (-.025 * B, .025 * B)]
        curl, tc = s.A.get(f"{side}_hand", (0,))[0], s.A.get(f"{side}_thumb", (0,))[0]
        fingers = []
        for z, ln in ((.018, .048), (.006, .052), (-.006, .049), (-.018, .039)):
            p, Rl, pts = np.array([0, -.058 * B, z * B]), np.eye(3), []
            pts.append(p.copy())
            for frac, bend in ((.45, 90), (.30, 100), (.25, 70)):
                Rl = Rl @ _r("z", -bend * curl)
                p = p + Rl @ np.array([0, -ln * B * frac, 0])
                pts.append(p.copy())
            fingers.append([L(q) for q in pts])
        p, d = np.array([-.004 * B, -.012 * B, .022 * B]), np.array([-.25, -.9, .36]) / np.linalg.norm([-.25, -.9, .36])
        ax = np.cross(d, [-1, 0, 0])
        pts = [p.copy()]
        for ln, bend in ((.025, 25), (.02, 40), (.015, 45)):
            d = _rot(ax, bend * tc) @ d
            p = p + d * ln * B
            pts.append(p.copy())
        fingers.append([L(q) for q in pts])
        return np.array(palm), [np.array(f) for f in fingers]

    def points(s):
        """그릴 때 기준이 되는 점들(cm): 관절과 정수리, 턱, 눈, 코, 입, 발끝, 발뒤꿈치, 손바닥, 손끝"""
        J = s.joints()
        out = {j: P for j, (P, R) in J.items()}
        c, R, (sx, sy, sz) = s._head()
        face = lambda f: c + R @ np.array([0, sy * (1 - 2 * f), sz * math.sqrt(max(1 - (1 - 2 * f) ** 2, 0))])
        out.update(head_c=c, crown=c + R @ np.array([0, sy, 0]), chin=c + R @ np.array([0, -sy * .92, sz * .38]),
                   brow=face(.40), eyes=face(.50), nose=face(.67), mouth=face(.78))
        for side in "lr":
            P, Ra = J[f"{side}_ankle"]
            out[f"{side}_heel"] = P + Ra @ np.array([0, -.04 * s.b, -.03 * s.b])
            out[f"{side}_toe"] = P + Ra @ np.array([0, -.035 * s.b, .112 * s.b])
            palm, fingers = s._hand(side)
            out[f"{side}_palm"] = palm.mean(0)
            out[f"{side}_fingertip"] = fingers[1][-1]
            out[f"{side}_thumbtip"] = fingers[4][-1]
            sg = 1 if side == "l" else -1
            out[f"{side}_eye"] = out[f"{side}_pupil"] = s._hl((sg * .36, -.02, math.sqrt(1 - .36 ** 2 - .02 ** 2)))
            out[f"{side}_cheek"] = s._hl((sg * .5, -.32, math.sqrt(1 - .25 - .1)))
        out["nose_tip"] = s._hl((0, -.33, 1.18))
        out["lips"] = s._hl((0, -.6, math.sqrt(1 - .36)))
        return out

    def parts(s):
        """볼록한 덩어리들. 인형(마네킹)의 겉모습이고, 머리카락(kind="hair")과 옷(kind="cloth")을 입혔으면 그것도 들어 있다."""
        return s._body() + s._hair() + s._cloth()

    def _hl(s, local):
        """머리의 자리(머리 반지름 단위: x 인물의 왼쪽, y 위, z 얼굴 쪽) -> cm"""
        c, R, semi = s._head()
        return c + (np.asarray(local, float) * semi) @ R.T

    def _body(s):
        J, B, u = s.joints(), s.b, s.build
        P = lambda j: J[j][0]
        out = []
        c, R, semi = s._head()
        out.append(_Part("head", _ellipsoid(c, R, semi), s))
        out.append(_Part("jaw", _ellipsoid(s._hl((0, -.42, .22)), R, semi * np.array([.74, .56, .72])), s))   # 턱과 뺨: 옆에서 보면 턱이 앞으로 나온다
        out.append(_Part("nose", _blob([(s._hl((0, -.08, .9)), .07 * semi[0]), (s._hl((0, -.33, 1.1)), .1 * semi[0])]), s))
        for side, sg in (("l", 1), ("r", -1)):
            out.append(_Part(f"{side}_ear", _ellipsoid(s._hl((sg * .97, -.14, -.06)), R, semi * np.array([.12, .22, .15])), s))
        out.append(_Part("neck", _blob([(P("neck"), .032 * B * u), (P("head"), .03 * B * u)]), s))
        for name, j, cen, semi_ in (("chest", "chest", (0, .06, 0), (.085 * s.shoulders, .08, .06)), ("belly", "waist", (0, .05, .005), (.072, .065, .055)),
                                    ("pelvis", "pelvis", (0, -.01, -.005), (.095 * s.hips, .065, .065))):
            Pj, Rj = J[j]
            out.append(_Part(name, _ellipsoid(Pj + Rj @ (np.array(cen) * B), Rj, np.array(semi_) * B * np.array([u, 1, u])), s))
        for side in "lr":
            q = lambda j: P(f"{side}_{j}")
            out += [_Part(f"{side}_delt", _blob([(q("clav"), .022 * B * u), (q("shoulder"), .032 * B * u)]), s),
                    _Part(f"{side}_upper_arm", _blob([(q("shoulder"), .028 * B * u), (q("elbow"), .022 * B * u)]), s),
                    _Part(f"{side}_forearm", _blob([(q("elbow"), .023 * B * u), (q("wrist"), .016 * B * u)]), s),
                    _Part(f"{side}_thigh", _blob([(q("hip"), .052 * B * u), (q("knee"), .034 * B * u)]), s),
                    _Part(f"{side}_shin", _blob([(q("knee"), .034 * B * u), (q("ankle"), .022 * B * u)]), s)]
            Pa, Ra = J[f"{side}_ankle"]
            out.append(_Part(f"{side}_foot", _blob([(Pa, .02 * B), (Pa + Ra @ (np.array([0, -.024, -.028]) * B), .016 * B),
                                                    (Pa + Ra @ (np.array([0, -.03, .105]) * B), .01 * B)]), s))
            palm, fingers = s._hand(side)
            out.append(_Part(f"{side}_hand", np.vstack([palm, _blob([(q("wrist"), .016 * B)])]), s))
            for i, f in enumerate(fingers):             # 손가락마다 마디를 따라 가늘어지는 덩어리. 4는 엄지
                r0 = (.0068 if i == 4 else .0058) * B
                out.append(_Part(f"{side}_finger{i}", _blob([(p, r0 * (1 - .12 * k)) for k, p in enumerate(f)]), s))
        return out

    HAIR = dict(  # 머리 모양: (얼굴 쪽을 자르는 면의 법선, 거리), (목덜미를 자르는 면), 부피
        short=((0, -.45, .89), .52, (0, -.85, -.52), .8, 1.07),
        crop=((0, -.45, .89), .58, (0, -.85, -.52), .85, 1.04),
        bob=((0, -.1, .99), .22, (0, -1, -.1), .75, 1.12),
        long=((0, -.1, .99), .22, (0, -1, -.1), .85, 1.12),
        bun=((0, -.45, .89), .52, (0, -.85, -.52), .7, 1.06))

    def _hair(s):
        """머리카락: 머리 껍질에서 얼굴 쪽과 목덜미를 평면으로 잘라 낸 볼록한 덩어리(가르마는 그리는 쪽이 정한다)"""
        if not s.hairdo:
            return []
        nf, df, nn, dn, k = s.HAIR[s.hairdo]
        u = _SPH * k
        keep = (u @ np.array(nf) < df * np.linalg.norm(nf)) & (u @ np.array(nn) < dn * np.linalg.norm(nn))
        cov = ("head", "l_ear", "r_ear") if s.hairdo in ("bob", "long") else ("head",)
        out = [_Part("hair", s._hl(np.vstack([u[keep], [[0, k, 0]]])), s, "hair", cov)]
        if s.hairdo == "long":
            J, B = s.joints(), s.b
            Pc, Rc = J["chest"]
            out.append(_Part("hair_back", _blob([(s._hl((0, -.2, -.75)), .85 * s._head()[2][0]), (Pc + Rc @ (np.array([0, .07, -.07]) * B), .05 * B)]),
                             s, "hair", ("neck",)))
        if s.hairdo == "bun":
            out.append(_Part("hair_bun", _blob([(s._hl((0, .55, -.85)), .35 * s._head()[2][0])]), s, "hair", ("head",)))
        return out

    def curves(s):
        """3D 안내선: (이름, 점들 cm, 보이는가(점마다) 또는 법선 또는 None, 종류)"""
        J, pts = s.joints(), s.points()
        P = lambda j: J[j][0]
        out = [("spine", np.array([P("pelvis"), P("waist"), P("chest"), P("neck"), P("head"), pts["crown"]]), None, "axis"),
               ("shoulders", np.array([P("l_shoulder"), P("l_clav"), P("neck"), P("r_clav"), P("r_shoulder")]), None, "axis"),
               ("hips", np.array([P("l_hip"), P("pelvis"), P("r_hip")]), None, "axis")]
        for side in "lr":
            q = lambda j: P(f"{side}_{j}") if j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") else pts[f"{side}_{j}"]
            out += [(f"{side}_arm", np.array([q("shoulder"), q("elbow"), q("wrist"), q("palm")]), None, "axis"),
                    (f"{side}_leg", np.array([q("hip"), q("knee"), q("ankle"), q("toe")]), None, "axis"),
                    (f"{side}_sole", np.array([q("heel"), q("toe")]), None, "axis")]
            palm, fingers = s._hand(side)
            for i, f in enumerate(fingers):
                out.append((f"{side}_finger{i}", f, None, "hand"))
        c, R, semi = s._head()
        sx, sy, sz = semi

        def on(local):                                  # 머리 겉면의 점과 그 법선
            p = c + local @ R.T
            n = (local / semi ** 2) @ R.T
            return p, n
        t = np.radians(np.linspace(-85, 88, 40))
        out.append(("face_center", *on(np.c_[np.zeros_like(t), sy * np.sin(t), sz * np.cos(t)]), "face"))
        a = np.radians(np.linspace(-75, 75, 31))
        for nm, f in (("brow", .40), ("eyes", .50), ("nose", .67), ("mouth", .78)):
            y = 1 - 2 * f
            k = math.sqrt(1 - y * y)
            out.append((f"face_{nm}", *on(np.c_[sx * k * np.sin(a), np.full_like(a, sy * y), sz * k * np.cos(a)]), "face"))
        for sgn in (1, -1):                             # 귀: 눈썹에서 코끝 높이까지, 머리 옆
            y = np.linspace(1 - 2 * .40, 1 - 2 * .67, 8)
            k = np.sqrt(1 - y * y)
            ang = np.radians(sgn * 95)
            out.append(("ear_" + ("l" if sgn > 0 else "r"), *on(np.c_[sx * k * math.sin(ang), sy * y, sz * k * math.cos(ang)]), "face"))
        return out + s._features() + s._folds()

    def _features(s):
        """얼굴을 그리는 선(kind="feature"): 눈썹, 눈, 콧방울, 입술, 귀. 머리가 향한 방향에서 계산하므로 고개를 돌리거나 숙여도 제자리에 온다.
        eyes: closed(감은 눈) | open(뜬 눈. 눈동자는 points의 l_pupil, r_pupil)"""
        c, R, semi = s._head()
        out = []

        def surf(x, y):                                 # 얼굴 앞면 위의 점(타원체 겉면)과 법선
            z = np.sqrt(np.clip(1 - x * x - y * y, .02, 1))
            loc = np.c_[x, y, z]
            return s._hl(loc), (loc / semi) @ R.T
        t = np.linspace(-1, 1, 7)
        for sd, sg in (("l", 1), ("r", -1)):
            ex = sg * .36
            out.append((f"{sd}_brow", *surf(ex + sg * t * .17 + .02 * sg, .17 + .04 * (1 - t * t) - .02 * t * sg), "feature"))
            if s.eyes == "open":
                up = surf(ex + t * .12, -.02 + .045 * (1 - t * t))
                lo = surf(ex + t * .12, -.02 - .025 * (1 - t * t))
                out += [(f"{sd}_eye_up", *up, "feature"), (f"{sd}_eye_lo", *lo, "feature")]
            else:
                out.append((f"{sd}_eye", *surf(ex + t * .12, -.03 - .035 * (1 - t * t)), "feature"))
            out.append((f"{sd}_ear_rim", s._hl(np.c_[np.full(7, sg * 1.04), -.14 + .2 * np.sin(np.linspace(-1.4, 1.6, 7)), -.06 + .13 * np.cos(np.linspace(-1.4, 1.6, 7))]),
                        np.tile(R[:, 0] * sg, (7, 1)), "feature"))
        tip = s._hl((0, -.33, 1.18))
        out.append(("nose", np.array([s._hl((.07, -.1, .98)), s._hl((.09, -.3, 1.08)), tip, s._hl((-.09, -.3, 1.08)), s._hl((-.07, -.1, .98))]),
                    np.tile(R[:, 2], (5, 1)), "feature"))
        out.append(("nostrils", np.array([s._hl((.1, -.38, 1.02)), s._hl((0, -.4, 1.06)), s._hl((-.1, -.38, 1.02))]), np.tile(R[:, 2], (3, 1)), "feature"))
        out.append(("lips", *surf(t * .17, -.58 + .02 * (1 - t * t)), "feature"))
        out.append(("lip_lo", *surf(t * .1, -.66 - .015 * (1 - t * t)), "feature"))
        return out

    def wear(s, hem=1.4, bulk=1.15, sleeves=1., collar=True, buttons=4, scarf=False, gloves=None, hat=None):
        """옷(외투, 웃옷)을 입힌다. 옷은 몸을 덮는 덩어리이고, 몸의 그 부분은 옷 밑으로 가려진다.
        hem: 밑단의 자리(0 엉덩이, 1 무릎, 2 발목. 짧은 웃옷 .1, 반코트 .6, 무릎 코트 1.1, 긴 코트 1.6),
        bulk: 옷의 부피(몸 굵기의 배율), sleeves: 소매 길이(1이면 손목까지, 0이면 소매 없음),
        collar: 깃과 여밈, buttons: 단추 수(0이면 없음), scarf: 목에 감은 목도리, gloves: None | "glove"(다섯 손가락) | "mitten"(벙어리장갑),
        hat: None | "beanie"(털모자) | "cap". wear(None)이면 벗긴다."""
        s.cloth = None if hem is None else dict(hem=float(hem), bulk=float(bulk), sleeves=float(sleeves), collar=bool(collar), buttons=int(buttons),
                                                scarf=bool(scarf), gloves=gloves, hat=hat)
        return s

    def style(s, hair=None, eyes=None):
        """머리 모양(short crop bob long bun, None이면 민머리 덩어리)과 눈(closed open)"""
        if hair is not None:
            s.hairdo = hair or None
        if eyes is not None:
            s.eyes = eyes
        return s

    def _torso(s, y, side=0., out=1.):
        """옷 몸판 겉면의 점과 법선. y: 높이(1 목 밑, 0 허리, -1 엉덩이 밑), side: -1(오른쪽)~1(왼쪽) 둘레의 자리, out: 1이면 앞, -1이면 뒤"""
        J, B, k = s.joints(), s.b, (s.cloth or {}).get("bulk", 1.)
        if y >= 0:
            Pj, Rj = J["chest"]
            cen, sem = np.array([0, .06, 0]) * B, np.array([.085 * s.shoulders, .08, .06]) * B
            ly = -.6 + 1.6 * y
        else:
            Pj, Rj = J["pelvis"]
            cen, sem = np.array([0, -.01, -.005]) * B, np.array([.095 * s.hips, .065, .065]) * B
            ly = .75 + 1.5 * y
        ly = float(np.clip(ly, -.97, .97))
        r = math.sqrt(1 - ly * ly)
        a = side * math.pi / 2
        loc = np.array([math.sin(a) * r, ly, out * math.cos(a) * r])
        p = Pj + Rj @ (cen + loc * sem * k * np.array([s.build, 1, s.build]))
        return p, Rj @ (loc / (sem * k))

    def _folds(s):
        """옷의 선(kind="fold"): 깃, 여밈, 단추, 소맷부리, 주머니, 팔꿈치 안쪽 주름, 허리의 당김 주름, 무릎이 미는 주름, 뒤트임"""
        if not s.cloth:
            return []
        cl, J, B = s.cloth, s.joints(), s.b
        k, hem = cl["bulk"], cl["hem"]
        P = lambda j: J[j][0]
        out = []

        def line(name, pairs):
            pts = np.array([p for p, n in pairs])
            nrm = np.array([n for p, n in pairs])
            out.append((name, pts, nrm, "fold"))
        if cl["collar"]:
            for sg in (1, -1):                         # 깃: 목 옆에서 가슴 앞 여밈까지 V자
                line(f"lapel{'lr'[sg < 0]}", [s._torso(1 - .5 * t, sg * (.42 - .4 * t), 1) for t in np.linspace(0, 1, 6)])
            Pn, Rc = P("neck"), J["chest"][1]
            a = np.linspace(-math.pi * .85, math.pi * .85, 15)
            ring = Pn + (np.c_[np.sin(a) * .058 * B * k, np.full_like(a, -.005 * B), -np.cos(a) * .05 * B * k]) @ Rc.T
            out.append(("collar", ring, np.c_[np.sin(a), np.zeros_like(a), -np.cos(a)] @ Rc.T, "fold"))
            stop = -1 - min(hem, 1.5) * .9
            line("opening", [s._torso(y, 0, 1) for y in np.linspace(.5, -1, 8)])
            if hem > .2:                               # 밑단 앞: 두 다리 사이로 내려간다
                lo = [(s._torso(-1, 0, 1)[0], s._torso(-1, 0, 1)[1])]
                for t in np.linspace(.2, 1, 5):
                    hk = min(hem, 1) * t
                    m = (P("l_hip") + P("r_hip")) / 2 * (1 - hk) + (P("l_knee") + P("r_knee")) / 2 * hk
                    if hem > 1 and t > .6:
                        m = m * .7 + (P("l_ankle") + P("r_ankle")) / 2 * .3 * (hem - 1)
                    fwd = J["pelvis"][1][:, 2]
                    lo.append((m + fwd * .07 * B * k, fwd))
                line("opening_lo", lo)
            for i in range(cl["buttons"]):
                p, n = s._torso(.35 - i * .38, .04, 1)
                a = np.linspace(0, 2 * math.pi, 9)
                u = np.cross(n, [0, 1, 0]); u /= np.linalg.norm(u) + 1e-9
                v = np.cross(n, u)
                out.append((f"button{i}", p + (np.outer(np.cos(a), u) + np.outer(np.sin(a), v)) * .006 * B, np.tile(n, (9, 1)), "fold"))
        for sg in (1, -1):                             # 주머니 덮개, 허리 옆 당김 주름, 뒤 솔기
            line(f"pocket{'lr'[sg < 0]}", [s._torso(-.55, sg * x, 1) for x in np.linspace(.45, .75, 4)])
            line(f"waist{'lr'[sg < 0]}", [s._torso(y, sg * (.86 + .04 * y), 1) for y in np.linspace(.15, -.25, 4)])
        line("back_seam", [s._torso(y, 0, -1) for y in np.linspace(.8, -1, 8)])
        for side in "lr":
            sh, el, wr = P(f"{side}_shoulder"), P(f"{side}_elbow"), P(f"{side}_wrist")
            bend = s.A.get(f"{side}_elbow", (0, 0))[0]
            u_, v_ = (wr - el) / np.linalg.norm(wr - el), (sh - el) / np.linalg.norm(sh - el)
            mid = u_ + v_
            if bend > 15 and np.linalg.norm(mid) > 1e-6:   # 팔꿈치 안쪽: 굽힌 만큼 주름이 늘어난다
                mid /= np.linalg.norm(mid)
                rr = .027 * B * k
                for j in range(1 + int(bend > 50)):
                    c0 = el + mid * rr * .9 + (u_ - v_) * rr * (j - .5) * .7
                    pts = np.array([c0 - u_ * rr * .8, c0, c0 - v_ * rr * .8])
                    out.append((f"{side}_elbow_fold{j}", pts, np.tile(mid, (3, 1)), "fold"))
            if cl["sleeves"] > 0:                       # 소맷부리
                end = el * (1 - min(cl["sleeves"], 1)) + wr * min(cl["sleeves"], 1)
                ax = (wr - el) / np.linalg.norm(wr - el)
                e1 = np.cross(ax, [0, 1, 0]); e1 = e1 / (np.linalg.norm(e1) + 1e-9) if np.linalg.norm(e1) > 1e-6 else np.cross(ax, [1, 0, 0])
                e2 = np.cross(ax, e1)
                a = np.linspace(0, 2 * math.pi, 17)
                d = np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2)
                out.append((f"{side}_cuff", end - ax * .02 * B + d * .023 * B * k, d, "fold"))
            if hem > .9:                               # 무릎이 외투를 밀어 생기는 주름: 무릎에서 엉덩이 쪽으로 벌어진다
                kn, hp = P(f"{side}_knee"), P(f"{side}_hip")
                fwd = J["pelvis"][1][:, 2]
                push = (kn - hp) @ fwd
                if push > .04 * B:
                    tip = kn + fwd * .045 * B * k
                    for dx in (-1, 1):
                        top = hp * .55 + kn * .45 + fwd * .06 * B * k + J["pelvis"][1][:, 0] * dx * .03 * B
                        out.append((f"{side}_knee_fold{dx}", np.array([tip, tip * .5 + top * .5, top]), np.tile(fwd, (3, 1)), "fold"))
        return out

    def _cloth(s):
        if not s.cloth:
            return []
        J, B, u = s.joints(), s.b, s.build
        cl = s.cloth
        hem, k, sl = cl["hem"], cl["bulk"], cl["sleeves"]
        P = lambda j: J[j][0]
        body = {p.name: p for p in s._body()}
        shell = lambda name: body[name].pts.mean(0) + (body[name].pts - body[name].pts.mean(0)) * k
        Pn, Rc = P("neck"), J["chest"][1]
        a = np.linspace(0, 2 * math.pi, 12, endpoint=False)
        neckband = Pn + np.c_[np.sin(a) * .05 * B * k, np.full_like(a, -.012 * B), np.cos(a) * .045 * B * k] @ Rc.T
        shoulders = _blob([(P("l_shoulder"), .03 * B * u * k), (P("r_shoulder"), .03 * B * u * k)])
        out = [_Part("coat", np.vstack([shell("chest"), shell("belly"), shell("pelvis"), shoulders, neckband]), s, "cloth",   # 어깨는 목에서 비스듬히 내려온다
                     ("chest", "belly", "pelvis", "l_delt", "r_delt"))]
        if hem > .05:
            sph, cov = [], ["pelvis"]
            for side in "lr":
                q = lambda j: P(f"{side}_{j}")
                for t in np.linspace(0, min(hem, 1), 6):
                    sph.append((q("hip") * (1 - t) + q("knee") * t, (.052 - .018 * t) * B * u * k + .022 * B * t))
                cov.append(f"{side}_thigh")
                if hem > 1:
                    for t in np.linspace(0, min(hem - 1, 1), 5):
                        sph.append((q("knee") * (1 - t) + q("ankle") * t, (.034 - .012 * t) * B * u * k + .022 * B * (1 + t)))
                    cov.append(f"{side}_shin")
            out.append(_Part("skirt", np.vstack([_blob(sph), shell("pelvis")]), s, "cloth", cov))
        if sl > 0:
            for side in "lr":
                q = lambda j: P(f"{side}_{j}")
                out.append(_Part(f"{side}_sleeve_up", _blob([(q("shoulder"), .033 * B * u * k), (q("elbow"), .026 * B * u * k)]), s, "cloth",
                                 (f"{side}_upper_arm", f"{side}_delt")))
                end = q("elbow") * (1 - min(sl, 1)) + q("wrist") * min(sl, 1)
                out.append(_Part(f"{side}_sleeve_lo", _blob([(q("elbow"), .027 * B * u * k), (end, .023 * B * u * k)]), s, "cloth", (f"{side}_forearm",)))
        if cl.get("scarf"):                             # 목에 감은 목도리: 둘레 마디들과 앞으로 늘어진 끝
            a = np.linspace(0, 2 * math.pi, 10, endpoint=False)
            ring = Pn + np.c_[np.sin(a) * .052 * B * k, .004 * B - .02 * B * np.cos(a), np.cos(a) * .047 * B * k] @ Rc.T
            for i in range(10):
                back = math.cos(a[i]) < -.2
                out.append(_Part(f"scarf{i}", _blob([(ring[i], .021 * B), (ring[(i + 1) % 10], .021 * B)]), s, "cloth",
                                 ("neck",) if back else ("neck", "coat")))
            Pc = J["chest"][0]
            t0 = Pc + Rc @ (np.array([.025, .085, .075]) * B * np.array([1, 1, k]))
            for j, (dx, ln) in enumerate(((.0, .16), (.025, .12))):
                tail = [t0 + Rc @ (np.array([dx + .005 * i, -ln * i / 3, .006 * i]) * B) for i in range(4)]
                out.append(_Part(f"scarf_tail{j}", _blob([(p, .016 * B) for p in tail]), s, "cloth", ("coat", "chest")))
        for side in "lr":
            g = cl.get("gloves")
            if g == "mitten":                           # 벙어리장갑: 네 손가락이 한 덩어리
                fing = [p for p in s._body() if p.name in (f"{side}_hand",) + tuple(f"{side}_finger{i}" for i in range(4))]
                pts = np.vstack([p.pts for p in fing])
                c0 = pts.mean(0)
                out.append(_Part(f"{side}_mitten", c0 + (pts - c0) * 1.08, s, "cloth", tuple(p.name for p in fing)))
        if cl.get("hat"):
            c, R, semi = s._head()
            uu = _SPH * (1.12 if cl["hat"] == "beanie" else 1.08)
            keep = uu[:, 1] > (.28 if cl["hat"] == "beanie" else .38) - .12 * uu[:, 2]
            pts = s._hl(uu[keep])
            if cl["hat"] == "cap":
                pts = np.vstack([pts, s._hl(np.array([[x, .3, z] for x in (-.7, .7) for z in (1.1, 1.5)]))])
            out.append(_Part("hat", pts, s, "cloth", ("head", "hair")))
            if cl["hat"] == "beanie":                   # 방울
                out.append(_Part("hat_pom", _blob([(s._hl((0, 1.2, -.05)), .24 * semi[0])]), s, "cloth", ("hat",)))
        return out

    def ground(s, y=0., on="feet"):
        """가장 낮은 곳이 높이 y에 닿게 몸 전체를 올리거나 내린다.
        on: feet(발바닥), seat(엉덩이와 허벅지 아래: 앉은 자세), knees(무릎: 무릎 꿇기), 또는 부위 이름 목록"""
        names = dict(feet=("l_foot", "r_foot"), seat=("l_thigh", "r_thigh", "pelvis"), knees=("l_shin", "r_shin")).get(on, on)
        if isinstance(names, str):
            names = (names,)
        low = min(p.pts[:, 1].min() for p in s._body() if p.name in names)
        s.root[1] += y - low
        s._cache = None
        return s

    def reach(s, limb, target, pole=None, end="wrist"):
        """팔이나 다리 끝을 target(cm)에 가져다 놓는다(두 마디 역운동학). limb: l_arm r_arm l_leg r_leg.
        팔은 손목(end="palm"이면 손바닥 가운데), 다리는 발목이 target에 온다. pole: 팔꿈치나 무릎이 향할 점(cm).
        닿지 않으면 가장 가까운 데까지 뻗고 notes에 남긴다. 결과는 관절 각도로 저장된다."""
        side, kind = limb.split("_")
        arm = kind == "arm"
        j0, j1, j2 = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist") if arm else (f"{side}_hip", f"{side}_knee", f"{side}_ankle")
        T = np.asarray(target, float)
        J = s.joints()
        S, Rp = J[j0][0], J[PARENT[j0]][1]
        a, b = np.linalg.norm(s.OFF[j1]), np.linalg.norm(s.OFF[j2])
        if arm and end == "palm":
            b += .029 * s.b
        D = T - S
        d0 = np.linalg.norm(D)
        d = min(max(d0, abs(a - b) + 1e-3), a + b - 1e-3)
        dv = D / max(d0, 1e-9)
        Rb = J["pelvis"][1]
        sg = 1 if side == "l" else -1
        if pole is None:
            pole = S + Rb @ (np.array([.6 * sg, -1, -.6]) if arm else np.array([.08 * sg, -.3, 1])) * 50
        pp = np.asarray(pole, float) - S
        pp = pp - (pp @ dv) * dv
        if np.linalg.norm(pp) < 1e-6:
            pp = np.cross(dv, Rb[:, 0])
        pp /= np.linalg.norm(pp)
        ca = np.clip((a * a + d * d - b * b) / (2 * a * d), -1, 1)
        E = S + a * (ca * dv + math.sqrt(1 - ca * ca) * pp)
        Tq = S + dv * d
        bend = 180 - math.degrees(math.acos(np.clip((a * a + b * b - d * d) / (2 * a * b), -1, 1)))
        u = Rp.T @ ((E - S) / a)
        if side == "r":
            u = _M @ u
        raise_ = math.degrees(math.acos(np.clip(-u[1], -1, 1)))
        toward = math.degrees(math.atan2(u[0], u[2])) if math.hypot(u[0], u[2]) > 1e-6 else 0.
        best = None
        lo_t, hi_t = LIMITS[_kind(j0)][2]
        for tw in np.arange(lo_t, hi_t + .01, 2.):
            s.set(**{j0: (raise_, toward, tw), j1: (bend, s.A.get(j1, (0, 0))[1]) if arm else bend})
            e = np.linalg.norm(s._end(side, arm, end) - Tq)
            if best is None or e < best[0]:
                best = (e, tw)
        lo = best[1]
        for tw in np.arange(max(lo - 2, lo_t), min(lo + 2, hi_t) + .01, .1):
            s.set(**{j0: (raise_, toward, tw), j1: (bend, s.A.get(j1, (0, 0))[1]) if arm else bend})
            e = np.linalg.norm(s._end(side, arm, end) - Tq)
            if e < best[0]:
                best = (e, tw)
        s.set(**{j0: (raise_, toward, best[1]), j1: (bend, s.A.get(j1, (0, 0))[1]) if arm else bend})
        miss = float(np.linalg.norm(s._end(side, arm, end) - T))
        key = f"{limb}_reach"
        if miss > 1:
            s.notes[key] = f"{s.name}.{limb}: 목표에 {miss:.0f}cm 못 미친다(팔다리 길이나 관절 범위)"
        else:
            s.notes.pop(key, None)
        return s

    def _end(s, side, arm, end):
        J = s.joints()
        if not arm:
            return J[f"{side}_ankle"][0]
        P, R = J[f"{side}_wrist"]
        return P + R @ np.array([0, -.029 * s.b, 0]) if end == "palm" else P

    def look(s, target, share=.6):
        """얼굴이 target(cm)을 보게 목과 머리를 돌린다. share: 목이 맡는 몫"""
        T = np.asarray(target, float)
        for _ in range(4):
            J = s.joints()
            c, R, _s = s._head()
            Rc = J["chest"][1]
            want = Rc.T @ (T - c)
            have = Rc.T @ R[:, 2]
            yaw = lambda v: math.degrees(math.atan2(v[0], v[2]))
            pitch = lambda v: math.degrees(math.atan2(-v[1], math.hypot(v[0], v[2])))
            dt, db = yaw(want) - yaw(have), pitch(want) - pitch(have)
            n, h = s.A.get("neck", (0, 0, 0)), s.A.get("head", (0, 0, 0))
            s.set(neck=(n[0] + db * share, n[1] + dt * share, n[2]), head=(h[0] + db * (1 - share), h[1] + dt * (1 - share), h[2]))
        return s

    BONE_R = dict(waist=.08, chest=.075, neck=.065, head=.03, clav=.05, shoulder=.03, elbow=.025, wrist=.019, hip=.07, knee=.043, ankle=.028)

    def _bones(s):
        """뼈를 따라 찍은 점들과 그 자리의 살 두께(cm). 몸끼리 부딪히는지 볼 때 쓴다"""
        J = s.joints()
        P, R = [], []
        for a, p in JOINTS:
            if p is None:
                continue
            for t in np.linspace(0, 1, 5):
                P.append(J[a][0] * t + J[p][0] * (1 - t))
                R.append(s.BONE_R[_kind(a)] * s.b * s.build)
        return np.array(P), np.array(R)

    def state(s):
        return dict(type="Figure", args=dict(height=s.height, heads=s.heads, build=s.build, shoulders=s.shoulders, hips=s.hips, facing=s.facing, name=s.name),
                    root=s.root.tolist(), angles={k: list(v) for k, v in s.A.items()}, cloth=s.cloth, hair=s.hairdo, eyes=s.eyes)

    @staticmethod
    def restore(d):
        f = Figure(**d["args"])
        f.root = np.array(d["root"], float)
        f.set(**{k: tuple(v) for k, v in d["angles"].items()})
        f.cloth = d.get("cloth")
        if f.cloth:
            f.wear(**f.cloth)
        f.hairdo, f.eyes = d.get("hair"), d.get("eyes", "closed")
        return f


# ───────────────────────── 기본 입체 ─────────────────────────
class Box:
    """상자. at=(x, y, z): 밑면의 가운데, size=(너비 x, 높이 y,깊이 z), turn: y축으로 돌린 각도"""

    def __init__(s, at=(0, 0, 0), size=(40, 40, 40), turn=0, name="box"):
        s.at, s.size, s.turn, s.name = np.array(at, float), np.array(size, float), float(turn), name
        s.R = _r("y", s.turn)

    def corners(s):
        w, h, d = s.size
        return np.array([s.at + s.R @ np.array([x * w / 2, y * h, z * d / 2]) for y in (0, 1) for z in (-1, 1) for x in (-1, 1)])

    FACES = [((0, 1, 3, 2), (0, -1, 0)), ((4, 5, 7, 6), (0, 1, 0)), ((0, 1, 5, 4), (0, 0, -1)), ((2, 3, 7, 6), (0, 0, 1)),
             ((0, 2, 6, 4), (-1, 0, 0)), ((1, 3, 7, 5), (1, 0, 0))]

    def parts(s):
        return [_Part(s.name, s.corners(), s)]

    def curves(s, cam):
        C = s.corners()
        vis = [bool(cam.facing(C[list(f)].mean(0), s.R @ np.array(n, float))) for f, n in s.FACES]
        edges = {}
        for (f, _), v in zip(s.FACES, vis):
            for a, b in zip(f, f[1:] + f[:1]):
                k = tuple(sorted((a, b)))
                edges[k] = edges.get(k, False) or v
        return [(f"{s.name}_edge{a}{b}", C[[a, b]], v, "edge") for (a, b), v in edges.items()]

    def inside(s, p):
        """점이 상자 안으로 들어간 깊이(cm, 밖이면 0 이하)"""
        q = s.R.T @ (np.asarray(p, float) - s.at)
        w, h, d = s.size
        return float(min(w / 2 - abs(q[0]), q[1], h - q[1], d / 2 - abs(q[2])))

    def top(s):
        return float(s.at[1] + s.size[1])

    def state(s):
        return dict(type="Box", args=dict(at=s.at.tolist(), size=s.size.tolist(), turn=s.turn, name=s.name))


class Lathe:
    """회전체: 그릇, 컵, 병, 꽃병, 원기둥, 우산. profile=[(반지름, 높이), ...]를 밑에서 위로 적는다(at에서 축을 따라 잰 cm).
    open=True면 윗면이 뚫려 있다(그릇, 컵). 축은 세로이고, tilt만큼 toward 쪽으로 기울일 수 있다(0 앞, 90 오른쪽 +x)."""

    def __init__(s, at=(0, 0, 0), profile=((10, 0), (10, 20)), open=False, name="lathe", seg=48, tilt=0, toward=0):
        s.at, s.open, s.name, s.seg = np.array(at, float), bool(open), name, int(seg)
        s.tilt, s.toward = float(tilt), float(toward)
        t = math.radians(s.toward)
        s.R = _rot([math.cos(t), 0, -math.sin(t)], s.tilt)          # 세로축(y)을 toward 쪽으로 tilt만큼
        p = np.asarray(profile, float)
        s.profile = p
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]       # 고르게 다시 나눈다
        t = np.linspace(0, L[-1], max(int(L[-1] / max(L[-1] / 40, .5)), 8))
        s.rr, s.yy = np.interp(t, L, p[:, 0]), np.interp(t, L, p[:, 1])

    def world(s, local):
        return s.at + np.asarray(local, float) @ s.R.T

    def axis(s):
        return s.R[:, 1]

    def ring(s, r, y, n=None):
        a = np.linspace(0, 2 * math.pi, n or s.seg, endpoint=False)
        return s.world(np.c_[r * np.cos(a), np.full_like(a, y), r * np.sin(a)])

    def parts(s):
        out = []
        for i in range(len(s.rr) - 1):                  # 이웃한 두 고리 사이는 볼록하다
            pts = np.vstack([s.ring(s.rr[i], s.yy[i], 24), s.ring(s.rr[i + 1], s.yy[i + 1], 24)])
            out.append(_Part(f"{s.name}", pts, s))
        return out

    def _slope(s):
        dr, dy = np.gradient(s.rr), np.gradient(s.yy)
        return np.where(np.abs(dy) > 1e-9, dr / np.where(np.abs(dy) > 1e-9, dy, 1), 0)

    def curves(s, cam):
        out = []
        D = s.R.T @ (s.at - cam.eye)                    # 축을 세운 자리에서 본 눈
        eye_y = -D[1]
        rho, phi = math.hypot(D[0], D[2]), math.atan2(D[2], D[0])
        sl = s._slope()
        left, right = [], []
        for r, y, k in zip(s.rr, s.yy, sl):            # 겉모습의 윤곽: 시선이 겉면을 스치는 자리
            K = k * (y + D[1]) - r
            if r < 1e-6 or rho < 1e-6 or abs(K) > rho:
                left.append(None), right.append(None)
                continue
            dth = math.acos(K / rho)
            for lst, th in ((left, phi + dth), (right, phi - dth)):
                lst.append(s.world([r * math.cos(th), y, r * math.sin(th)]))
        for nm, lst in (("l", left), ("r", right)):
            run = []
            for p in lst + [None]:
                if p is None:
                    if len(run) > 1:
                        out.append((f"{s.name}_contour_{nm}{len(out)}", np.array(run), None, "edge"))
                    run = []
                else:
                    run.append(p)
        idx = sorted(set([0, len(s.rr) - 1] + [int(np.argmin(np.abs(s.yy - y))) for _, y in s.profile]))
        a = np.linspace(0, 2 * math.pi, 73)
        for i in idx:
            r, y = s.rr[i], s.yy[i]
            if r < 1e-6:
                continue
            P = s.world(np.c_[r * np.cos(a), np.full_like(a, y), r * np.sin(a)])
            N = np.c_[np.cos(a), np.full_like(a, -sl[i]), np.sin(a)] @ s.R.T
            vis = cam.facing(P, N)
            if (i == len(s.rr) - 1 and eye_y > y) or (i == 0 and eye_y < y):
                vis = np.ones_like(vis)                 # 위에서 내려다본 입구(뚜껑), 밑에서 올려다본 밑면은 고리 전체가 보인다
            out.append((f"{s.name}_ring{i}", P, vis, "edge"))
        return out

    def inside(s, p):
        if s.open:
            return 0.                                   # 그릇 안에 손을 넣는 것은 괜찮다
        q = s.R.T @ (np.asarray(p, float) - s.at)
        if q[1] < s.yy[0] or q[1] > s.yy[-1]:
            return 0.
        r = float(np.interp(q[1], s.yy, s.rr))
        return min(r - math.hypot(q[0], q[2]), q[1] - s.yy[0], s.yy[-1] - q[1])

    def top(s):
        return float(max(s.world([0, y, 0])[1] for y in s.yy))

    def state(s):
        return dict(type="Lathe", args=dict(at=s.at.tolist(), profile=s.profile.tolist(), open=s.open, name=s.name, tilt=s.tilt, toward=s.toward))


def Cylinder(at=(0, 0, 0), r=10, h=20, open=False, name="cylinder", tilt=0, toward=0):
    """원기둥. at: 밑면의 가운데. tilt, toward: 축을 기울인다(막대, 눕힌 병)"""
    return Lathe(at, [(r, 0), (r, h)], open, name, tilt=tilt, toward=toward)


def umbrella(grip=(0, 100, 0), d=95, shaft=82, tilt=0, toward=0, name="umbrella"):
    """우산. grip: 손잡이를 쥔 자리(cm), d: 펼친 지름, shaft: 손잡이에서 꼭지까지. tilt, toward: 기울기.
    대는 늘 덮개의 한가운데를 지난다. 얼굴을 가리지 않게 하려면 대를 옮기지 말고 우산 전체를 기울인다."""
    R = d / 2
    hc = .3 * R
    t = math.radians(toward)
    ax = _rot([math.cos(t), 0, -math.sin(t)], tilt)[:, 1]
    g = np.asarray(grip, float)
    rim = g + ax * (shaft - hc - 2)
    prof = [(R, 0)] + [(R * x, hc * (1 - x ** 2) ** .8) for x in np.linspace(.9, .03, 8)]
    canopy = Lathe(rim, prof, True, f"{name}_canopy", tilt=tilt, toward=toward)
    stick = Lathe(g, [(.7, 0), (.7, shaft)], False, f"{name}_shaft", tilt=tilt, toward=toward)
    return Group([canopy, stick], name, "umbrella", dict(grip=g.tolist(), d=d, shaft=shaft, tilt=tilt, toward=toward, name=name))


def bowl(at=(0, 0, 0), d=16, h=7, foot=.45, name="bowl"):
    """사발. d: 입구 지름, h: 높이, foot: 굽 지름의 비율"""
    R, f = d / 2, d / 2 * foot
    t = np.linspace(0, 1, 14)
    prof = [(f, 0), (f, .08 * h)] + [(f + (R - f) * math.sin(x * math.pi / 2) ** .75, .08 * h + .92 * h * x) for x in t[1:]]
    return Lathe(at, prof, True, name)


def cup(at=(0, 0, 0), d=8, h=9, taper=.85, name="cup"):
    """잔. taper: 밑지름 / 입구 지름"""
    return Lathe(at, [(d / 2 * taper, 0), (d / 2 * (taper + (1 - taper) * .5), h * .5), (d / 2, h)], True, name)


def bottle(at=(0, 0, 0), d=7, h=28, neck=.32, shoulder=.62, name="bottle"):
    """병. neck: 목 지름의 비율, shoulder: 어깨가 시작하는 높이의 비율"""
    R, n = d / 2, d / 2 * neck
    prof = [(R * .96, 0), (R, h * .04), (R, h * shoulder)]
    for x in np.linspace(0, 1, 8)[1:]:
        prof.append((n + (R - n) * math.cos(x * math.pi / 2) ** 1.5, h * (shoulder + (.86 - shoulder) * x)))
    prof += [(n, h * .97), (n * 1.12, h)]
    return Lathe(at, prof, False, name)


class Group:
    """여러 입체를 한 물건으로 묶는다(탁자, 의자)"""

    def __init__(s, items, name="group", kind="group", args=None):
        s.items, s.name, s.kind, s.args = list(items), name, kind, args or {}

    def parts(s):
        return [p for it in s.items for p in it.parts()]

    def curves(s, cam):
        return [c for it in s.items for c in it.curves(cam)]

    def inside(s, p):
        return max(it.inside(p) for it in s.items)

    def state(s):
        if s.kind == "group":
            return dict(type="group", args=dict(name=s.name), items=[it.state() for it in s.items])
        return dict(type=s.kind, args=s.args)


def table(at=(0, 0, 0), size=(90, 60), height=74, top=3.5, leg=5, turn=0, name="table"):
    """탁자. size=(너비, 깊이), height: 윗면까지의 높이"""
    w, d = size
    R = _r("y", turn)
    at = np.array(at, float)
    parts = [Box(at + [0, height - top, 0], (w, top, d), turn, f"{name}_top")]
    for i, (x, z) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        p = at + R @ np.array([x * (w / 2 - leg), 0, z * (d / 2 - leg)])
        parts.append(Box(p, (leg, height - top, leg), turn, f"{name}_leg{i}"))
    return Group(parts, name, "table", dict(at=at.tolist(), size=list(size), height=height, top=top, leg=leg, turn=turn, name=name))


def chair(at=(0, 0, 0), seat=45, size=44, back=42, leg=4, turn=0, name="chair"):
    """의자. at: 바닥의 가운데, seat: 앉는 면의 높이, back: 등받이 높이(앉는 면에서). turn=0이면 앉은 사람이 +z를 본다"""
    R, at, t = _r("y", turn), np.array(at, float), 3.
    parts = [Box(at + R @ np.array([0, seat - t, 0]), (size, t, size), turn, f"{name}_seat"),
             Box(at + R @ np.array([0, seat, -size / 2 + 1.5]), (size, back, 3), turn, f"{name}_back")]
    for i, (x, z) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(Box(at + R @ np.array([x * (size / 2 - leg), 0, z * (size / 2 - leg)]), (leg, seat - t, leg), turn, f"{name}_leg{i}"))
    return Group(parts, name, "chair", dict(at=at.tolist(), seat=seat, size=size, back=back, leg=leg, turn=turn, name=name))


_MAKERS = dict(Figure=Figure.restore, Box=lambda d: Box(**d["args"]), Lathe=lambda d: Lathe(**d["args"]),
               table=lambda d: table(**d["args"]), chair=lambda d: chair(**d["args"]),
               umbrella=lambda d: umbrella(**d["args"]),
               group=lambda d: Group([_MAKERS[x["type"]](x) for x in d["items"]], d["args"]["name"]))


# ───────────────────────── 장면 ─────────────────────────
def _split(P, vis):
    """보이는 구간과 가려진 구간으로 나눈다"""
    if vis is None:
        return [(P, True)]
    vis = np.asarray(vis, bool)
    out, i = [], 0
    while i < len(P):
        j = i
        while j + 1 < len(P) and vis[j + 1] == vis[i]:
            j += 1
        seg = P[max(i - 1, 0):j + 1] if i > 0 else P[i:j + 1]
        if len(seg) > 1:
            out.append((seg, bool(vis[i])))
        i = j + 1
    return out


_SEG = {1: ((3, 2),), 2: ((2, 1),), 3: ((3, 1),), 4: ((0, 1),), 5: ((3, 0), (2, 1)), 6: ((0, 2),), 7: ((3, 0),), 8: ((3, 0),),
        9: ((0, 2),), 10: ((0, 1), (3, 2)), 11: ((0, 1),), 12: ((3, 1),), 13: ((2, 1),), 14: ((3, 2),)}


def _trace(mask):
    """bool 마스크의 경계를 이은 폴리라인들(마칭 스퀘어). 좌표는 (x, y) 화소"""
    f = np.pad(np.asarray(mask, bool), 1).astype(np.uint8)
    case = f[:-1, :-1] * 8 + f[:-1, 1:] * 4 + f[1:, 1:] * 2 + f[1:, :-1]
    mid = lambda i, j, e: ((j + .5, i), (j + 1, i + .5), (j + .5, i + 1), (j, i + .5))[e]   # 위, 오른쪽, 아래, 왼쪽
    nxt = {}
    for i, j in zip(*np.nonzero((case > 0) & (case < 15))):
        for a, b in _SEG[int(case[i, j])]:
            p, q = mid(i, j, a), mid(i, j, b)
            nxt.setdefault(p, []).append(q)
            nxt.setdefault(q, []).append(p)
    seen, out = set(), []
    for start in list(nxt):
        if start in seen:
            continue
        line, cur, prev = [start], start, None
        seen.add(start)
        while True:
            cand = [q for q in nxt[cur] if q != prev and q not in seen]
            if not cand:
                break
            prev, cur = cur, cand[0]
            seen.add(cur)
            line.append(cur)
        if len(line) > 3:
            p = np.array(line) - 1                      # 덧댄 한 칸을 뺀다
            if np.hypot(*(p[0] - p[-1])) < 1.5:
                p = np.vstack([p, p[:1]])
            k = np.ones(5) / 5                          # 계단을 고른다
            sm = np.c_[np.convolve(np.pad(p[:, 0], 2, "edge"), k, "valid"), np.convolve(np.pad(p[:, 1], 2, "edge"), k, "valid")]
            out.append(sm[::2] if len(sm) > 8 else sm)
    out.sort(key=lambda q: -len(q))
    return out


def clip(pts, mask, res=1., step=1.):
    """획의 점들을 마스크 안에 든 구간으로 자른다. 돌려준 구간마다 c.stroke를 따로 부른다.
    mask: (h*res, w*res) bool(Scene.visible, Scene.mask 또는 hand.poly). 예: for q in clip(pts, sc.visible("ledge")): c.stroke(...)"""
    p = np.asarray(pts, float)
    seg = np.hypot(*np.diff(p, axis=0).T)
    L = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, L[-1], max(int(L[-1] / step), 1) + 1)
    q = np.c_[np.interp(t, L, p[:, 0]), np.interp(t, L, p[:, 1])]
    h, w = mask.shape
    x, y = np.round(q[:, 0] * res).astype(int), np.round(q[:, 1] * res).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    ok[ok] = mask[y[ok], x[ok]]
    out, i = [], 0
    while i < len(q):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(q) and ok[j + 1]:
            j += 1
        if j > i:
            run = q[i:j + 1]
            out.append(run[np.unique(np.r_[np.linspace(0, len(run) - 1, min(len(run), 40)).round().astype(int)])])
        i = j + 1
    return out


class Scene:
    """한 카메라로 보는 인물과 물건들. 그래서 그릇 입구의 타원, 탁자의 기울기, 사람과 의자의 크기가 서로 맞는다.
    c: 캔버스(w, h만 쓴다) 또는 w, h. eye, look, lens, shift: Camera와 같다. floor: 바닥 높이(cm)"""

    def __init__(s, c=None, w=None, h=None, eye=(0, 150, 600), look=(0, 90, 0), lens=50, shift=(0, 0), floor=0., up=(0, 1, 0)):
        w, h = (c.w, c.h) if c is not None else (w, h)
        s.cam = Camera(w, h, eye, look, lens, shift, up)
        s.w, s.h, s.floor = float(w), float(h), float(floor)
        s.items = {}

    # ── 만들기
    def add(s, item):
        if item.name in s.items:
            raise ValueError(f"이미 있는 이름: {item.name}")
        s.items[item.name] = item
        return item

    def figure(s, name, **kw):
        return s.add(Figure(name=name, **kw))

    def box(s, name, **kw):
        return s.add(Box(name=name, **kw))

    def __getitem__(s, k):
        return s.items[k]

    def figures(s):
        return [v for v in s.items.values() if isinstance(v, Figure)]

    def solids(s):
        return [v for v in s.items.values() if not isinstance(v, Figure)]

    # ── 화면 좌표
    def xy(s, item, point):
        """인물의 점(관절, crown, eyes, l_toe 등)이 캔버스의 어디에 오는가. 예: sc.xy("a", "neck")"""
        f = s.items[item] if isinstance(item, str) else item
        return tuple(map(float, s.cam.project(f.points()[point])))

    def size(s, item, point, cm):
        """그 점의 깊이에서 cm 길이가 캔버스 단위로 얼마인가(팔 굵기, 그릇 지름 등)"""
        f = s.items[item] if isinstance(item, str) else item
        return float(s.cam.scale(f.points()[point]) * cm)

    def outline(s, item, part=None):
        """덩어리의 윤곽 다각형(캔버스 좌표). part를 안 주면 물건 전체의 덩어리 목록"""
        it = s.items[item] if isinstance(item, str) else item
        ps = [p for p in it.parts() if part is None or p.name == part]
        if not ps:
            raise KeyError(f"{it.name}에 그런 부위가 없다: {part}. 있는 부위: {', '.join(sorted(set(p.name for p in it.parts())))}")
        out = [p.outline(s.cam) for p in ps]
        return out[0] if part is not None and len(out) == 1 else out

    def lines(s, kinds=("axis", "outline", "cloth", "hair", "face", "hand", "edge"), names=None, hidden=False):
        """안내선 목록. 각 항목: dict(pts=캔버스 좌표 (N,2), item, part, kind, hidden, depth). 먼 것부터.
        kind: axis 뼈대, outline 몸의 덩어리, cloth 옷, hair 머리카락, face 얼굴 기준선, hand 손가락, edge 물건의 모서리,
        contour 한 덩어리 바깥선, feature 얼굴을 그리는 선(눈썹, 눈, 코, 입술, 귀), fold 옷의 선(깃, 여밈, 단추, 소맷부리, 주름)"""
        out = []
        for it in s.items.values():
            if names is not None and it.name not in names:
                continue
            if "contour" in kinds:
                dz = float(np.mean([p.depth(s.cam) for p in it.parts()]))
                for q in s.contour(it.name):
                    out.append(dict(pts=q, item=it.name, part="contour", kind="contour", hidden=False, depth=dz))
            for p in it.parts():
                kind = p.kind if p.kind in ("cloth", "hair") else "outline"
                if kind in kinds:
                    o = p.outline(s.cam)
                    if len(o) > 2:
                        out.append(dict(pts=np.vstack([o, o[:1]]), item=it.name, part=p.name, kind=kind, hidden=False, depth=p.depth(s.cam)))
            cv = it.curves() if isinstance(it, Figure) else it.curves(s.cam)
            for nm, P, vis, kind in cv:
                if kind not in kinds:
                    continue
                if isinstance(vis, np.ndarray) and vis.ndim == 2:   # 법선이 왔다
                    vis = s.cam.facing(P, vis)
                elif vis is not None and not isinstance(vis, np.ndarray):
                    vis = np.full(len(P), bool(vis))
                for seg, v in _split(P, vis):
                    if not v and not hidden:
                        continue
                    xy = s.cam.project(seg)
                    ok = np.isfinite(xy).all(1)
                    if ok.sum() > 1:
                        out.append(dict(pts=xy[ok], item=it.name, part=nm, kind=kind, hidden=not v, depth=float(np.nanmean(s.cam.depth(seg)))))
        out.sort(key=lambda d: -d["depth"])
        return out

    def trace(s, c, tool="pencil", width=.8, color=(.35, .35, .35), kinds=("axis", "outline", "face"), names=None, r=None, wobble=.004, **kw):
        """안내선을 캔버스에 실제 획으로 긋는다(획 기록에 남는다). 연하게: 연필이면 flow=.15 안팎.
        r: 손떨림용 난수(np.random.default_rng). 나중에 덮이거나 지워질 밑선으로만 쓴다."""
        n = 0
        for L in s.lines(kinds, names):
            p = L["pts"]
            if len(p) > 48:
                p = p[np.linspace(0, len(p) - 1, 48).round().astype(int)]
            if r is not None and wobble:
                span = np.hypot(*np.ptp(p, axis=0)) + 1
                p = p + r.normal(0, span * wobble, p.shape)
            c.stroke(tool, p, width, color, **kw)
            n += 1
        return n

    # ── 실루엣
    def mask(s, names=None, res=1., parts=None):
        """덩어리들을 칠한 실루엣. (h*res, w*res) bool. names: 물건 이름 목록, parts: 부위 이름 목록"""
        from PIL import Image, ImageDraw
        im = Image.new("L", (max(int(round(s.w * res)), 1), max(int(round(s.h * res)), 1)), 0)
        d = ImageDraw.Draw(im)
        for it in s.items.values():
            if names is not None and it.name not in names:
                continue
            for p in it.parts():
                if parts is not None and p.name not in parts:
                    continue
                o = p.outline(s.cam)
                if len(o) > 2:
                    d.polygon([tuple(q) for q in o * res], fill=255)
        return np.asarray(im) > 0

    def order(s):
        """물건과 사람의 이름을 먼 것부터. 이 순서로 칠하면 가까운 것이 먼 것을 덮는다"""
        return sorted(s.items, key=lambda k: -float(np.mean([p.depth(s.cam) for p in s.items[k].parts()])))

    def zmap(s, res=1.):
        """화소마다 가장 앞에 보이는 덩어리. (라벨 배열 (h*res, w*res), [(물건 이름, 부위 이름), ...]). 라벨 0은 빈 곳이다.
        덩어리마다 깊이 하나로 겹침을 가리므로 서로 파고든 덩어리에서는 어림이다. 옷은 그 밑의 몸을 늘 덮는다."""
        from PIL import Image, ImageDraw
        W, H = max(int(round(s.w * res)), 1), max(int(round(s.h * res)), 1)
        todo = []
        for it in s.items.values():
            ps = it.parts()
            raw = {p.name: p.depth(s.cam) for p in ps}
            dz = {k: v for k, v in raw.items()}
            for p in ps:                                # 덮는 것(옷, 머리카락)은 덮이는 것보다 앞에 온다. 다만 그 뒤에 있으면(등 뒤에서 본 목도리 끝) 가려진다
                d = p.depth(s.cam)
                if p.covers:
                    cov = [dz[c] for c in p.covers if c in dz]
                    if cov and d <= max(raw[c] for c in p.covers if c in raw) + 5:
                        d = min(cov + [d]) - .5
                    dz[p.name] = d
                todo.append((d, it.name, p))
        todo.sort(key=lambda x: -x[0])
        im = Image.new("I", (W, H), 0)
        dr = ImageDraw.Draw(im)
        names = []
        for d, nm, p in todo:
            o = p.outline(s.cam)
            if len(o) > 2:
                names.append((nm, p.name))
                dr.polygon([tuple(q) for q in o * res], fill=len(names))
        return np.asarray(im, np.int32), names

    def visible(s, item, part=None, res=1.):
        """물건(또는 그 부위)에서 앞의 것에 가리지 않고 보이는 자리. (h*res, w*res) bool.
        뒤의 것을 나중에 칠할 때(창틀의 눈, 간판) 이 마스크 안에서만 칠하면 앞에 선 사람을 덮지 않는다"""
        lab, names = s.zmap(res)
        keep = [i + 1 for i, (nm, pn) in enumerate(names) if nm == item and (part is None or pn == part or (isinstance(part, (tuple, list)) and pn in part))]
        return np.isin(lab, keep)

    def contour(s, item, parts=None, res=2., min_len=6., visible=False):
        """물건(사람)의 덩어리를 합친 바깥선(캔버스 좌표 폴리라인 목록, 긴 것부터). 덩어리마다 따로 두른 선이 아니라
        몸통, 팔, 다리, 옷이 이어진 한 덩어리의 윤곽이다. 관절인형처럼 보이지 않게 이 선을 따라 윤곽을 잡는다.
        visible=True면 앞의 것에 가려진 자리를 뺀, 실제로 보이는 부분의 윤곽이다"""
        m = s.visible(item, parts, res) if visible else s.mask([item], res, parts)
        return [q / res for q in _trace(m) if np.hypot(*np.diff(q, axis=0).T).sum() / res >= min_len]

    # ── 검사
    def audit(s):
        """그리기 전에 알아야 할 어긋남을 문장으로 돌려준다: 관절 범위, 닿지 않은 팔다리, 바닥에 뜨거나 묻힌 발,
        물건을 뚫고 들어간 몸, 서로 뚫고 들어간 두 사람, 화면 밖으로 잘린 부분"""
        out = []
        for f in s.figures():
            out += list(f.notes.values())
            ps = f._body()
            low = min(p.pts[:, 1].min() for p in ps)
            feet = min(p.pts[:, 1].min() for p in ps if p.name.endswith("_foot"))
            if low < s.floor - 1.5:
                who = min(ps, key=lambda p: p.pts[:, 1].min()).name
                out.append(f"{f.name}: {who}가 바닥 아래로 {s.floor - low:.0f}cm 묻혀 있다")
            elif feet > s.floor + 3 and not s._held(f):
                out.append(f"{f.name}: 발이 바닥에서 {feet - s.floor:.0f}cm 떠 있다(받쳐 주는 물건도 없다)")
            J = f.joints()
            bones = [(a, p) for a, p in PARENT.items() if p] + [("l_wrist", "l_wrist"), ("r_wrist", "r_wrist")]
            for it in s.solids():
                worst = (0, None)
                for a, p in bones:
                    for t in np.linspace(0, 1, 7):
                        q = J[a][0] * t + J[p][0] * (1 - t)
                        dd = it.inside(q)
                        if dd > worst[0]:
                            worst = (dd, a if t > .5 else p)
                pts = f.points()
                for side in "lr":
                    for key, part in ((f"{side}_palm", f"{side}_hand"), (f"{side}_toe", f"{side}_foot")):
                        dd = it.inside(pts[key])
                        if dd > worst[0]:
                            worst = (dd, part)
                if worst[0] > .5:                   # 뼈가 물건 안에 있다. 살이 닿기만 한 것은 괜찮다
                    out.append(f"{f.name}: {worst[1]} 근처가 {it.name} 안으로 {worst[0]:.0f}cm 들어가 있다")
        fs = s.figures()
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                (pa, ra), (pb, rb) = fs[i]._bones(), fs[j]._bones()
                gap = np.linalg.norm(pa[:, None] - pb[None], axis=-1) - (ra[:, None] + rb[None]) * .6
                if gap.min() < 0:
                    out.append(f"{fs[i].name}, {fs[j].name}: 두 사람의 몸이 서로 뚫고 들어가 있다")
        for it in s.items.values():
            cut = []
            for p in it.parts():
                o = p.outline(s.cam)
                if len(o) and ((o[:, 0] < 0).any() or (o[:, 0] > s.w).any() or (o[:, 1] < 0).any() or (o[:, 1] > s.h).any()):
                    cut.append(p.name)
            if cut:
                out.append(f"{it.name}: 화면 밖으로 잘린다 - {', '.join(sorted(set(cut)))}")
        return out

    def _held(s, f):
        """인물이 의자나 탁자 위에 얹혀 있는가"""
        J = f.joints()
        for it in s.solids():
            for a in ("pelvis", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"):
                q = J[a][0] - [0, .06 * f.b, 0]
                if it.inside(q) > -1.5 or it.inside(q - [0, 3, 0]) > -1.5:
                    return True
        return False

    def check(s, src, name="check.jpg", height=900, ink=.08):
        """채색 전 검사. 세 화면을 나란히 저장한다: (1) 그림 + 안내선, (2) 실루엣(안내선 덩어리를 칠하고 그 위에 그린 선을 겹침), (3) 좌우로 뒤집은 그림.
        src: 캔버스(c) 또는 (H, W, 3) RGB 그림. 어긋남 목록(audit)과 부위마다 밑그림이 안내선을 얼마나 따라갔는지를 돌려주고 출력한다.
        따라간 정도는 안내선을 그대로 긋지 않고 손으로 그렸을 때만 뜻이 있다."""
        from PIL import Image, ImageDraw, ImageFilter
        img = src.look()[..., ::-1] if hasattr(src, "look") else np.asarray(src)
        img = np.ascontiguousarray(img[..., :3]).astype(np.uint8)
        k = height / img.shape[0]
        base = Image.fromarray(img).resize((max(int(img.shape[1] * k), 1), height), Image.LANCZOS)
        u = base.width / s.w                            # 캔버스 단위 -> 검사 화면 픽셀
        lum = np.asarray(base.convert("L"), float) / 255
        inkm = lum < np.median(lum) - ink

        def faded(im, a=.55):
            return Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), a)

        def dash(d, pts, col, w, on=6, off=5):
            seg = np.hypot(*np.diff(pts, axis=0).T)
            L = np.r_[0, np.cumsum(seg)]
            for a in np.arange(0, L[-1], on + off):
                t = np.linspace(a, min(a + on, L[-1]), 4)
                q = np.c_[np.interp(t, L, pts[:, 0]), np.interp(t, L, pts[:, 1])]
                d.line([tuple(x) for x in q], fill=col, width=w)

        COL = dict(axis=(220, 40, 40), outline=(235, 120, 20), cloth=(20, 150, 140), hair=(120, 80, 40), face=(150, 40, 200), hand=(200, 60, 120),
                   edge=(30, 110, 210), contour=(40, 40, 40), feature=(90, 20, 120), fold=(20, 110, 100))
        p1 = faded(base, .35)
        d1 = ImageDraw.Draw(p1)
        ls = s.lines(hidden=True) + s.lines(kinds=("feature", "fold"))
        zs = [L["depth"] for L in ls]
        z0, z1 = (min(zs), max(zs)) if zs else (0, 1)
        for L in ls:
            far = (L["depth"] - z0) / max(z1 - z0, 1e-6)
            col = tuple(int(c + (255 - c) * .45 * far) for c in COL[L["kind"]])
            pts = L["pts"] * u
            w = 3 if L["kind"] == "axis" else 2
            if L["hidden"]:
                dash(d1, pts, col, 1)
            else:
                d1.line([tuple(q) for q in pts], fill=col, width=w, joint="curve")
        for f in s.figures():
            for nm, P in f.points().items():
                if nm in dict(JOINTS) or nm in ("crown", "chin"):
                    x, y = s.cam.project(P) * u
                    if np.isfinite(x):
                        d1.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(220, 40, 40))
        hz = s.cam.horizon()
        if hz is not None and 0 <= hz <= s.h:
            dash(d1, np.array([[0, hz * u], [base.width, hz * u]]), (60, 160, 90), 1, 10, 8)
        m = Image.fromarray(np.uint8(s.mask(res=u) * 255)).resize(base.size)
        p2 = Image.new("RGB", base.size, (238, 238, 232))
        tone = Image.new("RGB", base.size, (70, 70, 80))
        p2.paste(tone, mask=m)
        red = Image.new("RGB", base.size, (230, 60, 40))
        p2.paste(red, mask=Image.fromarray(np.uint8(inkm * 255)))
        p3 = base.transpose(Image.FLIP_LEFT_RIGHT)
        gap = 12
        sheet = Image.new("RGB", (base.width * 3 + gap * 2, height), (255, 255, 255))
        for i, p in enumerate((p1, p2, p3)):
            sheet.paste(p, (i * (base.width + gap), 0))
        out = Path(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=90)
        rep = s.audit()
        if inkm.any():                                  # 밑그림이 안내선을 따라갔는가
            r = max(int(.012 * min(base.size)), 1)
            near = np.asarray(Image.fromarray(np.uint8(inkm * 255)).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0
            for it in s.items.values():
                low = []
                for p in it.parts():
                    o = p.outline(s.cam) * u
                    if len(o) < 3:
                        continue
                    im = Image.new("L", base.size, 0)
                    ImageDraw.Draw(im).line([tuple(q) for q in np.vstack([o, o[:1]])], fill=255, width=1)
                    edge = np.asarray(im) > 0
                    if edge.sum() > 8:
                        low.append((float(near[edge].mean()), p.name))
                if low:
                    tot = np.mean([v for v, _ in low])
                    bad = sorted(set(nm for v, nm in low if v < .35))
                    if tot < .9 or bad:
                        rep.append(f"{it.name}: 윤곽의 {tot * 100:.0f}% 근처에 선이 있다" + (f". 거의 비어 있는 부위: {', '.join(bad)}" if bad else ""))
        print(f"[검사] {out}")
        for line in rep or ["어긋남 없음"]:
            print(" -", line)
        return rep

    # ── 저장
    def save(s, name="scene", folder="work"):
        """work/<name>.json에 남긴다. 다음 단계 스크립트에서 Scene.load(c)로 그대로 불러온다."""
        d = Path(folder)
        d.mkdir(parents=True, exist_ok=True)
        data = dict(w=s.w, h=s.h, floor=s.floor, camera=s.cam.args(), items=[it.state() for it in s.items.values()])
        (d / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return s

    @staticmethod
    def load(c=None, name="scene", folder="work"):
        data = json.loads((Path(folder) / f"{name}.json").read_text(encoding="utf-8"))
        s = Scene(None, data["w"], data["h"], floor=data["floor"], **data["camera"])
        for d in data["items"]:
            s.add(_MAKERS[d["type"]](d))
        return s
