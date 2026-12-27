"""모델, 보정 값, 지도 파일의 기본 위치를 찾는다.

찾는 순서
  1. 소스 폴더 (<워크스페이스>/src/webcam_vision/...)
  2. 설치 폴더 (<워크스페이스>/install/webcam_vision/share/webcam_vision/...)
소스 폴더를 먼저 보는 이유: 보정을 다시 한 뒤 빌드를 다시 하지 않아도 새 값이 쓰이게 하려고.
둘 다 없으면 소스 폴더 쪽 경로를 돌려준다. 그래야 오류 메시지에 어디에 두면 되는지가 나온다.
"""
from pathlib import Path

PACKAGE = "webcam_vision"
# 이 파일은 <패키지>/webcam_vision/paths.py 에 있다
_HERE_ROOT = Path(__file__).resolve().parent.parent


def share_dir():
    """설치된 share/webcam_vision 폴더. 설치되어 있지 않으면 None."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory(PACKAGE))
    except Exception:  # ROS 환경이 없거나 빌드하지 않은 경우
        return None


def source_root():
    """소스 폴더 <워크스페이스>/src/webcam_vision. 못 찾으면 None.

    python으로 바로 실행하거나 symlink-install이면 이 파일 옆에 package.xml이 있다.
    보통 빌드면 이 파일은 site-packages 안에 있으므로, 설치 폴더에서 위로 올라가며
    src/webcam_vision 을 찾는다.
    """
    if (_HERE_ROOT / "package.xml").is_file():
        return _HERE_ROOT
    share = share_dir()
    if share is not None:
        for folder in share.parents:
            candidate = folder / "src" / PACKAGE
            if (candidate / "package.xml").is_file():
                return candidate
    return None


def find(sub, name):
    """`sub/name`을 소스 폴더, 설치 폴더 순서로 찾는다."""
    candidates = []
    src = source_root()
    if src is not None:
        candidates.append(src / sub / name)
    share = share_dir()
    if share is not None:
        candidates.append(share / sub / name)
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0] if candidates else _HERE_ROOT / sub / name


def weight(name):
    """weights/ 안의 모델 파일 경로."""
    return find("weights", name)


def calibration(name="homography.json"):
    """calibration/ 안의 보정 파일 경로 (읽을 때)."""
    return find("calibration", name)


def calibration_out(name="homography.json"):
    """보정 도구가 저장할 경로.

    소스 폴더를 찾으면 거기에 저장한다(Git에 올릴 수 있고, 다시 빌드해도 남는다).
    못 찾으면 설치 폴더에 저장한다. 이 경우 다시 빌드하면 덮어써지므로 도구가 알려 준다.
    """
    src = source_root()
    if src is not None:
        return src / "calibration" / name
    share = share_dir()
    if share is not None:
        return share / "calibration" / name
    return _HERE_ROOT / "calibration" / name


def find_map(name="map.yaml"):
    """팀 공용 지도 maps/map.yaml. 못 찾으면 빈 문자열.

    지도는 이 패키지 밖(저장소 맨 위의 maps/)에 있어서 설치되지 않는다.
    실행한 폴더, 소스 폴더, 설치 폴더에서 위로 올라가며 maps/<name>을 찾는다.
    """
    starts = [Path.cwd()]
    for extra in (source_root(), share_dir()):
        if extra is not None:
            starts.append(extra)
    for start in starts:
        for folder in [start, *start.parents]:
            candidate = folder / "maps" / name
            if candidate.is_file():
                return str(candidate)
    return ""
