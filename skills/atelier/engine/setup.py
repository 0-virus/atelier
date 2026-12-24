"""화실 준비: 전용 가상환경을 만들고(한 번만) 그 파이썬 경로를 출력한다. 다시 실행해도 안전하다."""
import os, subprocess, sys, venv
from pathlib import Path
cache = Path.home() / ("AppData/Local" if os.name == "nt" else ".cache") / "atelier"   # LOCALAPPDATA는 쓰지 않는다: 샌드박스가 다른 폴더로 바꾸기도 한다
env = cache / "venv"
py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if not py.exists():
    venv.create(env, with_pip=True)
if subprocess.run([py, "-c", "import numpy,cv2,PIL,imageio_ffmpeg,numba;numba.njit(lambda x:x)(1)"], capture_output=True).returncode:
    subprocess.run([py, "-m", "pip", "install", "-q", "numpy", "numba", "opencv-python-headless", "pillow", "imageio-ffmpeg"], check=True, stdout=sys.stderr)
# 어느 폴더에서든 import atelier가 되게 잇는다. 이어진 엔진의 내용이 같으면 쓰지 않는다: 샌드박스 안에서는 여기에 쓸 수 없고, 하네스마다 사본이 따로 있을 수 있다
LINK = """
import filecmp, importlib.util, sys, sysconfig
from pathlib import Path
new, old = Path(sys.argv[1]), importlib.util.find_spec("atelier")
names = [p.name for p in new.glob("*.py")]
if not old or len(filecmp.cmpfiles(Path(old.origin).parent, new, names, shallow=False)[0]) < len(names):
    Path(sysconfig.get_paths()["purelib"], "atelier_engine.pth").write_text(str(new), encoding="utf-8" if sys.version_info >= (3, 13) else None)
"""
subprocess.run([py, "-I", "-c", LINK, Path(__file__).resolve().parent], check=True)
sys.stdout.reconfigure(encoding="utf-8")
print(py.as_posix())
