#!/usr/bin/env python3
"""상자 라벨 데이터셋(merged_dataset) 하나로 YOLO 작업 4종류의 데이터셋을 만든다.

  datasets_detect : 상자 (기존 라벨 그대로)
  datasets_seg    : 윤곽. SAM에 사진과 기존 상자를 넣어 상자 안 물체의 윤곽을 그린다.
  datasets_obb    : 기울어진 상자. 윤곽을 감싸는 가장 작은 기울어진 상자를 계산한다.
  datasets_pose   : 특징점 2개(앞, 뒤). 사람이 찍은 점이 있어야 만들어진다.
  datasets_track  : 추적 ID. 사진을 촬영 순서대로 잇고 물체마다 같은 번호를 붙인다(MOT 형식).

네 폴더 모두 merged_dataset과 같은 사진, 같은 train/val/test 구성을 쓴다.
merged_dataset과 원본 사진은 읽기만 한다.

명령
  build       네 폴더를 만든다. 상자를 고친 뒤 다시 실행하면 바뀐 상자만 윤곽을 새로 그린다.
  pose-click  창에 사진을 띄워 앞, 뒤 점을 마우스로 찍는다.
  pose-auto   나머지 차의 점을 자동으로 찍는다. 위치는 윤곽의 긴 축에 두고 앞뒤만 모델로 가린다.

예
  ~/yolo/bin/python make_datasets.py build
  ~/yolo/bin/python make_datasets.py pose-click
  ~/yolo/bin/python make_datasets.py pose-auto
  ~/yolo/bin/python make_datasets.py pose-click --review
"""
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")
MARKER = "made_by_make_datasets.txt"
COLORS = [(255, 60, 40), (0, 200, 230), (0, 140, 255), (60, 200, 60), (220, 60, 220)]  # BGR


def die(msg):
    sys.exit("오류: " + msg)


def frame_key(stem):
    m = re.search(r"(\d+)$", stem)
    return (stem[: m.start()], int(m.group(1))) if m else (stem, -1)


# ---------------------------------------------------------------- 입력 읽기
def read_names(text):
    """data.yaml의 names를 읽는다. PyYAML이 없어도 되도록 직접 읽는다."""
    names, inside = {}, False
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        if not ln[0].isspace():
            inside = ln.split("#")[0].strip() == "names:"
            m = re.match(r"names:\s*\[(.*)\]", ln)
            if m:  # names: [Car, dummy]
                return [v.strip().strip("\"'") for v in m.group(1).split(",") if v.strip()]
            continue
        if not inside:
            continue
        m = re.match(r"\s+(\d+)\s*:\s*(.+?)\s*$", ln)
        if m:  # 0: "Car"
            v = m.group(2)
            try:
                v = json.loads(v) if v.startswith('"') else v.strip("'")
            except ValueError:
                v = v.strip('"')
            names[int(m.group(1))] = v
            continue
        m = re.match(r"\s+-\s*(.+?)\s*$", ln)
        if m:  # - Car
            names[len(names)] = m.group(1).strip("\"'")
    return [names[k] for k in sorted(names)]


def read_merged(src):
    """merged_dataset을 읽는다. (클래스 이름 목록, 사진 목록)"""
    src = Path(src).expanduser()
    yf = src / "data.yaml"
    if not yf.exists():
        die(f"{yf} 이 없어요. 먼저 autolabel.py merge를 실행하세요.")
    names = read_names(yf.read_text(encoding="utf-8"))
    if not names:
        die(f"{yf} 에 names가 없어요.")
    items = []
    for sp in SPLITS:
        d = src / "images" / sp
        if not d.is_dir():
            continue
        for img in sorted(d.iterdir(), key=lambda p: frame_key(p.stem)):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lf = src / "labels" / sp / (img.stem + ".txt")
            lines = []
            if lf.exists():
                for i, ln in enumerate(lf.read_text(encoding="utf-8").splitlines(), 1):
                    p = ln.split()
                    if not p:
                        continue
                    try:
                        cls, nums = int(p[0]), [float(v) for v in p[1:]]
                    except ValueError:
                        die(f"{lf} {i}번째 줄을 읽을 수 없어요: {ln}")
                    if len(nums) != 4 or not 0 <= cls < len(names):
                        die(f"{lf} {i}번째 줄이 상자 형식(클래스와 값 4개)이 아니에요: {ln}")
                    lines.append((cls, *nums))
            items.append({"stem": img.stem, "split": sp, "img": img, "boxes": lines})
    if not items:
        die(f"{src / 'images'} 에 사진이 없어요.")
    return names, items


def box_xyxy(b, w, h):
    """(cls, cx, cy, bw, bh) 비율 좌표를 픽셀 x0, y0, x1, y1로 바꾼다."""
    _, cx, cy, bw, bh = b
    return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)


def is_cut(b, edge):
    """상자가 사진 가장자리에 닿아 있으면(물체가 화면 밖으로 잘렸으면) True"""
    _, cx, cy, bw, bh = b
    return (cx - bw / 2 <= edge or cy - bh / 2 <= edge
            or cx + bw / 2 >= 1 - edge or cy + bh / 2 >= 1 - edge)


def box_key(b):
    return "%d %.6f %.6f %.6f %.6f" % b


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx0, by0, bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    iw, ih = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[3] * a[4] + b[3] * b[4] - inter)


# ---------------------------------------------------------------- 출력 폴더
class Placer:
    """사진을 새 폴더에 둔다. 같은 디스크면 하드링크(공간을 더 쓰지 않음), 안 되면 복사."""

    def __init__(self, copy):
        self.copy, self.linked, self.copied = copy, 0, 0

    def put(self, src, dst):
        if not self.copy:
            try:
                os.link(src, dst)
                self.linked += 1
                return
            except OSError:
                self.copy = True  # 이 디스크는 하드링크가 안 된다(exFAT 등)
        shutil.copy2(src, dst)
        self.copied += 1


def fresh_dir(out):
    """이 프로그램이 만든 폴더만 지우고 새로 만든다."""
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).exists():
            die(f"{out} 에 다른 파일이 있어요. 폴더를 옮기거나 --out으로 다른 위치를 주세요.")
        shutil.rmtree(out)
    for sp in SPLITS:
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    (out / MARKER).write_text("make_datasets.py가 만든 폴더. build를 다시 실행하면 지우고 새로 만든다.\n",
                              encoding="utf-8")


def write_yaml(out, names, splits, extra=()):
    y = [f"path: {json.dumps(str(out.resolve()), ensure_ascii=False)}"]
    y += [f"{sp}: images/{sp}" for sp in SPLITS if sp in splits]
    y += list(extra) + ["names:"]
    y += [f"  {i}: {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")


def write_dataset(out, names, items, placer, line_fn, extra=()):
    """line_fn(item) -> 라벨 줄 목록"""
    fresh_dir(out)
    for it in items:
        placer.put(it["img"], out / "images" / it["split"] / it["img"].name)
        lines = line_fn(it)
        (out / "labels" / it["split"] / (it["stem"] + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    write_yaml(out, names, {it["split"] for it in items}, extra)


def fmt(vals):
    return " ".join(f"{min(1.0, max(0.0, v)):.6f}" for v in vals)


# ---------------------------------------------------------------- 윤곽(SAM)
def mask_to_poly(mask, xyxy, min_fill):
    """SAM 마스크에서 상자 안의 가장 큰 덩어리의 윤곽을 꼭짓점 목록(픽셀)으로 만든다."""
    import cv2
    import numpy as np
    h, w = mask.shape
    x0, y0, x1, y1 = xyxy
    mx, my = max(3.0, 0.08 * (x1 - x0)), max(3.0, 0.08 * (y1 - y0))  # 상자 밖으로 조금은 허용
    X0, Y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
    X1, Y1 = min(w, int(x1 + mx) + 1), min(h, int(y1 + my) + 1)
    if X1 - X0 < 2 or Y1 - Y0 < 2:
        return None
    crop = np.ascontiguousarray(mask[Y0:Y1, X0:X1]).astype(np.uint8)
    cs, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < min_fill * (x1 - x0) * (y1 - y0):
        return None  # 상자에 비해 너무 작다: 물체를 못 잡은 것
    c = cv2.approxPolyDP(c, max(0.5, 0.004 * cv2.arcLength(c, True)), True)
    if len(c) < 3:
        return None
    return [[float(px + X0), float(py + Y0)] for px, py in c.reshape(-1, 2)]


def compute_polys(items, work, a):
    """모든 상자의 윤곽을 구한다. 결과를 저장해 두고, 다음에는 바뀐 상자만 다시 계산한다.

    각 사진에 it["polys"](상자와 같은 순서, 못 구하면 None)와 it["size"]를 채운다.
    """
    import cv2
    cache_dir = work / "sam_cache" / Path(a.sam_model).stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    model, n_new, n_img = None, 0, 0
    todo = sum(1 for it in items if it["boxes"])
    for it in items:
        cf = cache_dir / (it["stem"] + ".json")
        cache = {}
        if cf.exists() and not getattr(a, 'redo', False):
            try:
                cache = json.loads(cf.read_text(encoding="utf-8"))
            except ValueError:
                cache = {}
        if "size" not in cache:
            im = cv2.imread(str(it["img"]))
            if im is None:
                die(f"사진을 열 수 없어요: {it['img']}")
            cache = {"size": [im.shape[1], im.shape[0]], "polys": {}}
        w, h = cache["size"]
        it["size"] = (w, h)
        missing = [b for b in it["boxes"] if box_key(b) not in cache["polys"]]
        if missing:
            if model is None:
                try:
                    from ultralytics import SAM
                except ImportError:
                    die("ultralytics가 없어요. ~/yolo/bin/python 으로 실행하세요.")
                print(f"SAM 모델({a.sam_model})을 불러와요. 처음에는 내려받느라 시간이 걸려요.")
                model = SAM(a.sam_model)
            xyxys = [box_xyxy(b, w, h) for b in missing]
            # 사진 한 장씩 넣는다. 여러 장을 한꺼번에 넣으면 GPU 메모리가 모자랄 수 있다.
            kw = {"device": a.device} if a.device is not None else {}
            r = model(str(it["img"]), bboxes=[list(x) for x in xyxys], verbose=False, **kw)[0]
            masks = r.masks.data.cpu().numpy() if r.masks is not None else []
            if len(masks) != len(missing):
                masks = [None] * len(missing)
            for b, xyxy, m in zip(missing, xyxys, masks):
                cache["polys"][box_key(b)] = None if m is None else mask_to_poly(m, xyxy, a.min_fill)
            # 지금 라벨에 없는 상자의 기록은 버린다
            keep = {box_key(b) for b in it["boxes"]}
            cache["polys"] = {k: v for k, v in cache["polys"].items() if k in keep}
            cf.write_text(json.dumps(cache), encoding="utf-8")
            n_new += len(missing)
        it["polys"] = [cache["polys"].get(box_key(b)) for b in it["boxes"]]
        if it["boxes"]:
            n_img += 1
            if missing and n_img % 50 == 0:
                print(f"  윤곽 그리는 중 {n_img}/{todo}")
    return n_new


def rect_poly(b, w, h):
    x0, y0, x1, y1 = box_xyxy(b, w, h)
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def obb_corners(poly):
    import cv2
    import numpy as np
    return cv2.boxPoints(cv2.minAreaRect(np.float32(poly))).tolist()


def norm_pts(pts, w, h):
    out = []
    for x, y in pts:
        out += [x / w, y / h]
    return fmt(out)


def draw_preview(it, names, dest, kind, max_w=960):
    """확인용 사진. kind가 "seg"면 윤곽을, "obb"면 기울어진 상자를 그린다."""
    import cv2
    import numpy as np
    im = cv2.imread(str(it["img"]))
    w, h = it["size"]
    s = min(1.0, max_w / w)
    if s < 1:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    for b, poly in zip(it["boxes"], it["polys"]):
        col = COLORS[b[0] % len(COLORS)]
        shape = poly or rect_poly(b, w, h)
        if kind == "obb":
            shape = obb_corners(shape)
        cv2.polylines(im, [np.int32(np.array(shape) * s)], True, col, 2, cv2.LINE_AA)
        x0, y0, _, _ = box_xyxy(b, w, h)
        label = names[b[0]] + ("" if poly else " (BOX ONLY)")
        cv2.putText(im, label, (int(x0 * s), max(14, int(y0 * s) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, label, (int(x0 * s), max(14, int(y0 * s) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, col, 1, cv2.LINE_AA)
    cv2.imwrite(str(dest), im, [cv2.IMWRITE_JPEG_QUALITY, 80])


# ---------------------------------------------------------------- 윤곽의 긴 축
def axis_of(poly):
    """윤곽을 감싸는 기울어진 상자의 중심, 긴 축 방향(단위 벡터), 길이, 폭. 픽셀 단위."""
    import cv2
    import numpy as np
    box = cv2.boxPoints(cv2.minAreaRect(np.float32(poly)))
    e1, e2 = box[1] - box[0], box[2] - box[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    length, width = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if length < 1:
        return None
    return box.mean(axis=0), e1 / length, length, width


def along_axis(e, axis, w, h):
    """저장된 앞, 뒤 점이 긴 축 위 어디에 있는지. (앞 위치, 뒤 위치, 축과 이루는 각도)
    위치는 중심이 0이고 길이에 대한 비율이다."""
    import numpy as np
    c, u, length, _ = axis
    f = np.array([e["front"][0] * w, e["front"][1] * h])
    b = np.array([e["back"][0] * w, e["back"][1] * h])
    d = f - b
    n = float(np.linalg.norm(d))
    ang = 90.0 if n < 1e-6 else float(np.degrees(np.arccos(min(1.0, abs(float(d @ u)) / n))))
    return float((f - c) @ u) / length, float((b - c) @ u) / length, ang


def is_odd(e, axis, w, h):
    """앞, 뒤 점이 이상한가: 두 점이 너무 붙어 있거나, 차의 긴 방향과 크게 어긋난다."""
    if e is None or e["front"] is None or e["back"] is None or axis is None:
        return False
    tf, tb, ang = along_axis(e, axis, w, h)
    return abs(tf - tb) < 0.3 or ang > 25


class PolyCache:
    """build가 저장해 둔 윤곽을 읽기만 한다(없으면 None)."""

    def __init__(self, work, sam_model):
        self.dir, self.mem = work / "sam_cache" / Path(sam_model).stem, {}

    def axis(self, it, b):
        """(긴 축, 사진 너비, 높이). 윤곽이 없으면 축은 None."""
        if it["stem"] not in self.mem:
            f = self.dir / (it["stem"] + ".json")
            try:
                self.mem[it["stem"]] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
            except ValueError:
                self.mem[it["stem"]] = None
        c = self.mem[it["stem"]]
        if c is None:
            return None, 0, 0
        poly = c["polys"].get(box_key(b))
        return (axis_of(poly) if poly else None), c["size"][0], c["size"][1]


def aligned_crop(im, axis, flip, size=96, margin=1.25):
    """차의 긴 축이 가로가 되도록 돌려서 자른 정사각형 사진. flip이면 180도 돌린다."""
    import cv2
    import numpy as np
    c, u, length, _ = axis
    if flip:
        u = -u
    n = np.array([-u[1], u[0]])
    half = length * margin / 2
    src = np.float32([c - u * half - n * half, c + u * half - n * half, c - u * half + n * half])
    dst = np.float32([[0, 0], [size, 0], [0, size]])
    return cv2.warpAffine(im, cv2.getAffineTransform(src, dst), (size, size), flags=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- 특징점 저장소
def pose_file(work):
    return work / "pose_points.json"


def load_points(work):
    f = pose_file(work)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save_points(work, store):
    f = pose_file(work)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)


def find_point(store, stem, b):
    """저장된 점 가운데 이 상자의 것을 찾는다. 상자를 조금 고쳐도 찾도록 겹치는 정도로 맞춘다."""
    best, best_iou = None, 0.5
    for e in store.get(stem, []):
        if e["cls"] != b[0]:
            continue
        v = iou(b, (e["cls"], *e["box"]))
        if v >= best_iou:
            best, best_iou = e, v
    return best


def set_point(store, stem, b, front, back, src, conf=None):
    old = find_point(store, stem, b)
    if old is not None:
        store[stem].remove(old)
    e = {"cls": b[0], "box": list(b[1:]), "front": front, "back": back, "src": src}
    if conf is not None:
        e["conf"] = round(conf, 3)
    store.setdefault(stem, []).append(e)


def pose_classes(a, names):
    want = [c.strip() for c in a.pose_classes.split(",") if c.strip()]
    bad = [c for c in want if c not in names]
    if bad:
        die(f"--pose-classes의 {bad}는 클래스 {names}에 없어요.")
    return {names.index(c) for c in want}


def pose_line(b, e):
    if e is None or e["front"] is None or e["back"] is None:
        return f"{b[0]} {fmt(b[1:])} 0 0 0 0 0 0"
    return f"{b[0]} {fmt(b[1:])} {fmt(e['front'])} 2 {fmt(e['back'])} 2"


POSE_YAML = ("kpt_shape: [2, 3]  # 점 2개(0: 앞, 1: 뒤), 값 3개(x, y, 보임)",
             "flip_idx: [0, 1]  # 좌우로 뒤집어도 앞과 뒤는 바뀌지 않는다")


# ---------------------------------------------------------------- 추적 ID
def build_track(out, names, items, placer, fps, no_preview):
    """상자에 추적 ID를 붙여 MOT 형식으로 쓴다.

    추적은 사진이 촬영 순서대로 이어져야 해서 train/val/test로 나누지 않고 전부 순서대로 넣는다.
    프레임 번호가 끊기는 곳에서 시퀀스를 나눈다. 같은 클래스의 물체는 바로 앞 위치와 가장
    가까운 상자가 같은 ID를 이어받는다.
    """
    import cv2
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).exists():
            die(f"{out} 에 다른 파일이 있어요. 폴더를 옮기거나 --out으로 다른 위치를 주세요.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("make_datasets.py가 만든 폴더. build를 다시 실행하면 지우고 새로 만든다.\n",
                              encoding="utf-8")
    order = sorted(items, key=lambda it: frame_key(it["stem"]))
    seqs = [[order[0]]]
    for prev, cur in zip(order, order[1:]):
        (p0, f0), (p1, f1) = frame_key(prev["stem"]), frame_key(cur["stem"])
        if p0 == p1 and f1 - f0 == 1:
            seqs[-1].append(cur)
        else:
            seqs.append([cur])

    tracks, next_id = {}, 1  # id -> (클래스, 마지막 중심 x, y)
    check, n_box, seq_names = [], 0, []
    for k, seq in enumerate(seqs, 1):
        name = f"seq{k:02d}"
        seq_names.append(name)
        (out / name / "img1").mkdir(parents=True)
        (out / name / "gt").mkdir()
        gt, rows, writer = [], ["frame,name,split"], None
        for f, it in enumerate(seq, 1):
            placer.put(it["img"], out / name / "img1" / f"{f:06d}{it['img'].suffix.lower()}")
            rows.append(f"{f},{it['img'].name},{it['split']}")
            im = cv2.imread(str(it["img"])) if not no_preview or f == 1 else None
            if f == 1:
                h, w = im.shape[:2]
            # 가까운 것부터 차례로 짝짓는다
            pairs = sorted((((b[1] - t[1]) ** 2 + (b[2] - t[2]) ** 2, i, tid)
                            for i, b in enumerate(it["boxes"])
                            for tid, t in tracks.items() if t[0] == b[0]))
            ids, used = {}, set()
            for _, i, tid in pairs:
                if i not in ids and tid not in used:
                    ids[i] = tid
                    used.add(tid)
            per_class = {}
            for i, b in enumerate(it["boxes"]):
                if i not in ids:
                    ids[i], next_id = next_id, next_id + 1
                tracks[ids[i]] = (b[0], b[1], b[2])
                per_class[b[0]] = per_class.get(b[0], 0) + 1
                x0, y0, x1, y1 = box_xyxy(b, w, h)
                gt.append(f"{f},{ids[i]},{x0:.2f},{y0:.2f},{x1 - x0:.2f},{y1 - y0:.2f},1,{b[0] + 1},1")
                n_box += 1
                if im is not None and not no_preview:
                    col = COLORS[ids[i] % len(COLORS)]
                    cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), col, 2)
                    cv2.putText(im, f"ID {ids[i]} {names[b[0]]}", (int(x0), max(18, int(y0) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            if any(v > 1 for v in per_class.values()):
                check.append(f"{name} frame {f} {it['img'].name} " + ", ".join(
                    f"{names[c]} {v}개" for c, v in sorted(per_class.items()) if v > 1))
            if not no_preview:
                s = min(1.0, 960 / w)
                small = cv2.resize(im, (round(w * s) // 2 * 2, round(h * s) // 2 * 2))
                cv2.putText(small, f"{name} {f}/{len(seq)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2, cv2.LINE_AA)
                if writer is None:
                    writer = cv2.VideoWriter(str(out / name / "preview.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps * 2),
                                             (small.shape[1], small.shape[0]))
                writer.write(small)
        if writer is not None:
            writer.release()
        (out / name / "gt" / "gt.txt").write_text("\n".join(gt) + ("\n" if gt else ""), encoding="utf-8")
        (out / name / "frames.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (out / name / "seqinfo.ini").write_text(
            f"[Sequence]\nname={name}\nimDir=img1\nframeRate={fps:g}\nseqLength={len(seq)}\n"
            f"imWidth={w}\nimHeight={h}\nimExt={seq[0]['img'].suffix.lower()}\n", encoding="utf-8")
    id_class = {}
    for tid, t in sorted(tracks.items()):
        id_class.setdefault(names[t[0]], []).append(tid)
    (out / "README.txt").write_text(
        "MOT 형식의 추적 정답.\n"
        "  seqNN/img1/000001.jpg ...  촬영 순서대로 번호를 붙인 사진\n"
        "  seqNN/gt/gt.txt            한 줄 = frame,id,x,y,w,h,1,class,1  (x, y는 상자 왼쪽 위, 픽셀)\n"
        "  seqNN/frames.csv           프레임 번호와 원래 사진 이름\n"
        "  seqNN/preview.mp4          ID를 그린 확인용 영상\n"
        "class: " + ", ".join(f"{i + 1}={c}" for i, c in enumerate(names)) + "\n"
        "id: " + ", ".join(f"{c}={v}" for c, v in id_class.items()) + "\n", encoding="utf-8")
    (out / "check_frames.txt").write_text("\n".join(check) + ("\n" if check else ""), encoding="utf-8")
    print(f"track: 시퀀스 {len(seqs)}개({', '.join(f'{n} {len(q)}장' for n, q in zip(seq_names, seqs))}), "
          f"상자 {n_box}개, ID {len(tracks)}개 ("
          + ", ".join(f"{c}: {v}" for c, v in id_class.items()) + ")")
    if not no_preview:
        print(f"  ID를 그린 확인용 영상: {out / seq_names[0] / 'preview.mp4'}")
    if check:
        print(f"  주의: 같은 클래스의 상자가 2개 이상인 사진이 {len(check)}장이에요. 잘못 그려진 상자면 "
              f"ID가 늘어나요. 목록: {out / 'check_frames.txt'}")
    return out


# ---------------------------------------------------------------- build
def cmd_build(a):
    work = Path(a.work).expanduser()
    out_root = Path(a.out).expanduser().resolve()
    names, items = read_merged(a.src)
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    bad = [t for t in tasks if t not in ("detect", "seg", "obb", "pose", "track")]
    if bad:
        die(f"--tasks에 모르는 이름이 있어요: {bad}")
    n_box = sum(len(it["boxes"]) for it in items)
    count = {sp: sum(it["split"] == sp for it in items) for sp in SPLITS}
    print(f"입력: {a.src}")
    print(f"  사진 {len(items)}장 (train {count['train']}, val {count['val']}, test {count['test']}), "
          f"상자 {n_box}개, 클래스 {names}")
    placer = Placer(a.copy)
    made = {}

    if "detect" in tasks:
        out = out_root / "datasets_detect"
        write_dataset(out, names, items, placer,
                      lambda it: [f"{b[0]} {fmt(b[1:])}" for b in it["boxes"]])
        made["detect"] = out

    if "seg" in tasks or "obb" in tasks:
        n_new = compute_polys(items, work, a)
        print(f"윤곽: 새로 그린 상자 {n_new}개, 저장해 둔 것을 쓴 상자 {n_box - n_new}개")
        fallback = [(it, b) for it in items for b, p in zip(it["boxes"], it["polys"]) if p is None]

        def shapes(it):
            w, h = it["size"]
            return [(b, p or rect_poly(b, w, h)) for b, p in zip(it["boxes"], it["polys"])]

        if "seg" in tasks:
            out = out_root / "datasets_seg"
            write_dataset(out, names, items, placer, lambda it: [
                f"{b[0]} {norm_pts(p, *it['size'])}" for b, p in shapes(it)])
            made["segment"] = out
        if "obb" in tasks:
            out = out_root / "datasets_obb"
            write_dataset(out, names, items, placer, lambda it: [
                f"{b[0]} {norm_pts(obb_corners(p), *it['size'])}" for b, p in shapes(it)])
            made["obb"] = out
        first = made.get("segment") or made["obb"]
        (first / "box_only.txt").write_text("".join(
            f"{it['split']}/{it['stem']} {names[b[0]]}\n" for it, b in fallback), encoding="utf-8")
        if not a.no_preview:
            for kind, what in (("segment", "윤곽을"), ("obb", "기울어진 상자를")):
                if kind not in made:
                    continue
                (made[kind] / "preview").mkdir()
                for it in items:
                    draw_preview(it, names, made[kind] / "preview" / f"{it['split']}_{it['stem']}.jpg",
                                 "obb" if kind == "obb" else "seg")
                print(f"  {what} 그린 확인용 사진: {made[kind] / 'preview'}")
        if fallback:
            print(f"  주의: 윤곽을 못 그린 상자 {len(fallback)}개는 상자 모양을 그대로 넣었어요. "
                  f"목록: {first / 'box_only.txt'}")

    if "pose" in tasks:
        store = load_points(work)
        target = pose_classes(a, names)
        stat = {"human": 0, "auto": 0, "none": 0, "cut": 0}
        split_none = {sp: 0 for sp in SPLITS}

        def lines(it):
            res = []
            for b in it["boxes"]:
                e = find_point(store, it["stem"], b) if b[0] in target else None
                if b[0] in target:
                    k = e["src"] if e else ("cut" if is_cut(b, a.edge) else "none")
                    stat[k] += 1
                    if k == "none":
                        split_none[it["split"]] += 1
                res.append(pose_line(b, e))
            return res

        if not store:
            print("pose: 아직 찍은 점이 없어 datasets_pose는 만들지 않았어요. 먼저 pose-click을 실행하세요.")
        else:
            out = out_root / "datasets_pose"
            write_dataset(out, names, items, placer, lines, POSE_YAML)
            made["pose"] = out
            tn = ", ".join(names[c] for c in sorted(target))
            print(f"pose({tn}): 사람이 찍은 것 {stat['human']}개, 자동으로 찍은 것 {stat['auto']}개, "
                  f"점이 없는 것 {stat['none']}개, 화면 가장자리에서 잘려 점을 뺀 것 {stat['cut']}개")
            if stat["none"]:
                print(f"  주의: 점이 없는 물체는 상자만 학습돼요 (val {split_none['val']}개, "
                      f"test {split_none['test']}개). val과 test에 점이 없으면 pose 점수가 낮게 나와요.")

    track_out = None
    if "track" in tasks:
        track_out = build_track(out_root / "datasets_track", names, items, placer, a.fps, a.no_preview)

    if placer.copied:
        print(f"\n사진은 복사했어요({placer.copied}개). 이 디스크는 하드링크가 되지 않아요.")
    elif placer.linked:
        print(f"\n사진은 하드링크로 두었어요({placer.linked}개). 디스크 공간을 더 쓰지 않아요.")
    if made:
        print("\nselect_yolo의 config.yaml에서 data: 아래에 넣을 경로:")
        for t, out in made.items():
            print(f"  {t}: {out / 'data.yaml'}")
    if track_out:
        print(f"추적 정답(MOT 형식, select_yolo에는 넣지 않아요): {track_out}")


# ---------------------------------------------------------------- pose-click
def wanted(b, target, edge):
    """점을 찍을 대상인가: 점을 찍는 클래스이고 화면 가장자리에서 잘리지 않았다."""
    return b[0] in target and not is_cut(b, edge)


def targets_of(items, target, edge):
    return [(it, i) for it in items for i, b in enumerate(it["boxes"]) if wanted(b, target, edge)]


def pick_images(items, target, edge, count, is_done):
    """점을 찍을 사진을 촬영 순서 전체에서 고르게 고른다. 이미 다 찍은 사진도 count에 센다."""
    have = sorted((it for it in items if any(wanted(b, target, edge) for b in it["boxes"])),
                  key=lambda it: frame_key(it["stem"]))
    todo = [it for it in have if not is_done(it)]
    need = count - (len(have) - len(todo))
    if need >= len(todo):
        return todo
    return [todo[int((k + 0.5) * len(todo) / need)] for k in range(need)] if need > 0 else []


class ClickView:
    """상자 주변을 크게 잘라 보여 주고 화면 좌표와 사진 좌표를 바꿔 준다."""
    BAR = 56

    def __init__(self, it, i, names, cache):
        import cv2
        if cache.get("path") != it["img"]:
            cache["path"], cache["im"] = it["img"], cv2.imread(str(it["img"]))
        im = cache["im"]
        if im is None:
            die(f"사진을 열 수 없어요: {it['img']}")
        self.h, self.w = im.shape[:2]
        self.b, self.name = it["boxes"][i], names[it["boxes"][i][0]]
        x0, y0, x1, y1 = box_xyxy(self.b, self.w, self.h)
        pad = max(40.0, 0.6 * max(x1 - x0, y1 - y0))
        self.X0, self.Y0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        X1, Y1 = min(self.w, int(x1 + pad)), min(self.h, int(y1 + pad))
        self.s = min(8.0, 900 / (X1 - self.X0), 640 / (Y1 - self.Y0))
        self.base = cv2.resize(im[self.Y0:Y1, self.X0:X1], None, fx=self.s, fy=self.s,
                               interpolation=cv2.INTER_CUBIC)
        self.box_view = tuple(int(v) for v in (*self.to_view(x0, y0), *self.to_view(x1, y1)))

    def to_view(self, x, y):
        return (x - self.X0) * self.s, (y - self.Y0) * self.s

    def to_norm(self, vx, vy):
        return [min(1.0, max(0.0, (vx / self.s + self.X0) / self.w)),
                min(1.0, max(0.0, (vy / self.s + self.Y0) / self.h))]

    def render(self, pts, msg):
        """pts: 비율 좌표의 점 목록(앞, 뒤 순서)"""
        import cv2
        import numpy as np
        im = self.base.copy()
        cv2.rectangle(im, self.box_view[:2], self.box_view[2:], (0, 255, 255), 1)
        v = [tuple(int(c) for c in self.to_view(p[0] * self.w, p[1] * self.h)) for p in pts]
        if len(v) == 2:
            cv2.arrowedLine(im, v[1], v[0], (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.2)
        for p, col, t in zip(v, ((0, 0, 255), (255, 80, 0)), ("FRONT", "BACK")):
            cv2.circle(im, p, 6, col, -1, cv2.LINE_AA)
            cv2.circle(im, p, 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(im, t, (p[0] + 10, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        bar = np.zeros((self.BAR, max(im.shape[1], 760), 3), np.uint8)
        cv2.putText(bar, msg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, "SPACE save  F flip  R redo  X cannot tell  N skip  B back  Q quit", (8, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 220, 160), 1, cv2.LINE_AA)
        if im.shape[1] < bar.shape[1]:
            im = cv2.copyMakeBorder(im, 0, 0, 0, bar.shape[1] - im.shape[1], cv2.BORDER_CONSTANT)
        return np.vstack([im, bar])


def cmd_pose_click(a):
    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    names, items = read_merged(a.src)
    target = pose_classes(a, names)
    store = load_points(work)

    def state(it, i):
        e = find_point(store, it["stem"], it["boxes"][i])
        return e["src"] if e else None

    edge = -1.0 if a.include_cut else a.edge
    n_cut = sum(b[0] in target and is_cut(b, edge) for it in items for b in it["boxes"])
    if a.review:
        polys = PolyCache(work, a.sam_model)

        def odd(it, i):
            e = find_point(store, it["stem"], it["boxes"][i])
            return is_odd(e, *polys.axis(it, it["boxes"][i]))

        def conf(t):
            e = find_point(store, t[0]["stem"], t[0]["boxes"][t[1]])
            return e.get("conf", 0.0)

        odd_h = [t for t in targets_of(items, target, -1.0) if state(*t) == "human" and odd(*t)]
        autos = [t for t in targets_of(items, target, -1.0) if state(*t) == "auto"]
        if not a.by_time:
            autos.sort(key=conf)  # 모델이 자신 없어 한 것부터
        queue = odd_h + autos
        check = {(t[0]["stem"], t[1]) for t in odd_h}
        what = "자동으로 찍은 점을 확인해요"
        if odd_h:
            print(f"전에 저장한 점 가운데 두 점이 붙어 있거나 차 방향과 어긋난 것이 {len(odd_h)}개 있어 "
                  "먼저 띄워요(화면에 CHECK라고 나와요).")
    else:
        def is_done(it):
            return all(state(it, i) == "human" for i, b in enumerate(it["boxes"])
                       if wanted(b, target, edge))
        chosen = items if a.all else pick_images(items, target, edge, a.count, is_done)
        queue = [t for t in targets_of(chosen, target, edge) if state(*t) != "human"]
        what = "앞, 뒤 점을 찍어요"
        if n_cut:
            print(f"화면 가장자리에서 잘린 물체 {n_cut}개는 띄우지 않아요(--include-cut을 붙이면 띄워요).")
    if not queue:
        print("할 것이 없어요." + ("" if a.review or a.all else
                             " 더 찍으려면 --count를 늘리거나 --all을 붙이세요."))
        return
    print(f"{what}: {len(queue)}개")
    print("  마우스 왼쪽: 첫 번째는 앞(빨강), 두 번째는 뒤(파랑). 세 번째를 누르면 처음부터 다시.")
    print("  SPACE 저장하고 다음 / F 앞뒤 바꾸기 / R 다시 찍기 / X 앞뒤를 알 수 없음 / N 건너뛰기 / B 이전 / Q 끝내기")
    print("  창을 한 번 눌러야 키가 먹어요. 저장은 한 개마다 바로 돼요.")

    import cv2
    win = "pose-click"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    click, cache, done, k = [], {}, 0, 0
    check = check if a.review else set()
    cv2.setMouseCallback(win, lambda ev, x, y, *_: click.append((x, y))
                         if ev == cv2.EVENT_LBUTTONDOWN else None)
    while 0 <= k < len(queue):
        it, i = queue[k]
        b = it["boxes"][i]
        view = ClickView(it, i, names, cache)
        e = find_point(store, it["stem"], b)
        pts = [e["front"], e["back"]] if e and e["front"] and e["back"] else []
        was_auto = bool(pts) and e["src"] == "auto"
        click.clear()
        step, touched = 0, False
        while True:
            hint = ("CHECK: points look wrong. F = flip, or click to redo"
                    if a.review and (it["stem"], i) in check and not touched else
                    "AUTO. SPACE = OK, F = flip, or click to redo" if was_auto and len(pts) == 2 else
                    ("click FRONT", "click BACK", "SPACE = save")[len(pts)])
            cv2.imshow(win, view.render(pts, f"{k + 1}/{len(queue)}  {view.name}  {it['stem'][-12:]}  {hint}"))
            key = cv2.waitKey(30) & 0xFF
            while click:
                x, y = click.pop(0)
                if y >= view.base.shape[0] or x >= view.base.shape[1]:
                    continue
                if len(pts) == 2:
                    pts = []
                pts.append(view.to_norm(x, y))
                was_auto, touched = False, True
            if key in (ord("q"), ord("Q"), 27):
                step = None
                break
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    step = None
                    break
            except cv2.error:
                step = None
                break
            if key in (32, 13) and len(pts) == 2:
                set_point(store, it["stem"], b, pts[0], pts[1], "human")
                save_points(work, store)
                done += 1
                step = 1
            elif key in (ord("x"), ord("X")):
                set_point(store, it["stem"], b, None, None, "human")
                save_points(work, store)
                done += 1
                step = 1
            elif key in (ord("f"), ord("F")) and len(pts) == 2:
                pts, touched = [pts[1], pts[0]], True
            elif key in (ord("r"), ord("R")):
                pts, was_auto, touched = [], False, True
            elif key in (ord("n"), ord("N")):
                step = 1
            elif key in (ord("b"), ord("B")) and k > 0:
                step = -1
            if step:
                break
        if step is None:
            break
        k += step
    cv2.destroyAllWindows()
    n_h = sum(e["src"] == "human" for v in store.values() for e in v)
    print(f"\n이번에 저장한 것 {done}개. 지금까지 사람이 확인한 점: {n_h}개 ({pose_file(work)})")
    print("다음: pose-auto로 나머지를 자동으로 찍거나, build로 datasets_pose를 만드세요.")


# ---------------------------------------------------------------- pose-auto
def cmd_pose_auto(a):
    """나머지 차의 앞, 뒤 점을 자동으로 찍는다.

    점의 위치는 윤곽의 긴 축 위에 둔다(사람이 찍은 점이 축의 어디쯤인지 배워서 같은 자리에).
    그래서 남는 문제는 "어느 쪽이 앞인가" 하나뿐이고, 이것만 작은 분류 모델로 가린다.
    차를 긴 축이 가로가 되게 돌려 자른 사진을 쓰므로 차가 어느 방향을 보든 같은 모양으로 보인다.
    """
    import cv2
    import numpy as np
    work = Path(a.work).expanduser()
    names, items = read_merged(a.src)
    target = pose_classes(a, names)
    store = load_points(work)
    compute_polys(items, work, a)

    cars = []  # 잘리지 않은 차 전부
    for it in items:
        w, h = it["size"]
        for b, poly in zip(it["boxes"], it["polys"]):
            if not wanted(b, target, a.edge):
                continue
            axis = axis_of(poly) if poly else None
            e = find_point(store, it["stem"], b)
            cars.append({"it": it, "b": b, "axis": axis, "e": e, "w": w, "h": h,
                         "human": e is not None and e["src"] == "human"})
    good, odd = [], 0
    for c in cars:
        if not c["human"] or c["e"]["front"] is None or c["axis"] is None:
            continue
        if is_odd(c["e"], c["axis"], c["w"], c["h"]):
            odd += 1
            c["odd"] = True
            continue
        good.append(c)
    todo = [c for c in cars if not c["human"] or (a.redo_odd and c.get("odd"))]
    print(f"잘리지 않은 차 {len(cars)}개: 사람이 찍은 점 {sum(c['human'] for c in cars)}개"
          f"(그중 학습에 쓰는 것 {len(good)}개, 점이 이상해 빼는 것 {odd}개), 자동으로 찍을 것 {len(todo)}개")
    if odd and not a.redo_odd:
        print(f"  이상한 점 {odd}개는 그대로 둬요. --redo-odd를 붙이면 이것들도 자동으로 다시 찍어요.")
    if len(good) < a.min_images:
        die(f"학습에 쓸 수 있는 점이 {len(good)}개뿐이에요. pose-click으로 {a.min_images}개 이상 찍으세요.")
    if not todo:
        print("자동으로 찍을 차가 없어요.")
        return
    try:
        from ultralytics import YOLO
    except ImportError:
        die("ultralytics가 없어요. ~/yolo/bin/python 으로 실행하세요.")

    # 사람이 찍은 점이 긴 축의 어디쯤인지(중심 0, 길이에 대한 비율)
    pos = []
    for c in good:
        tf, tb, _ = along_axis(c["e"], c["axis"], c["w"], c["h"])
        c["sign"] = 1 if tf > tb else -1  # 축 방향이 앞인가
        pos.append((tf, tb) if tf > tb else (-tf, -tb))
    t_front, t_back = float(np.median([p[0] for p in pos])), float(np.median([p[1] for p in pos]))

    # 앞이 오른쪽인 사진(fwd)과 180도 돌린 사진(rev)으로 분류 모델을 학습한다
    boot = work / "pose_boot"
    ds = boot / "cls"
    if ds.exists():
        shutil.rmtree(ds)
    for sp in ("train", "val"):
        for k in ("fwd", "rev"):
            (ds / sp / k).mkdir(parents=True)
    imgs = {}

    def image(it):
        if imgs.get("path") != it["img"]:
            imgs["path"], imgs["im"] = it["img"], cv2.imread(str(it["img"]))
        return imgs["im"]

    good.sort(key=lambda c: frame_key(c["it"]["stem"]))
    for n, c in enumerate(good):
        c["val"] = (n // 3) % 5 == 2  # 붙어 있는 사진 3장씩 묶어 다섯 묶음마다 하나를 시험용으로
        sp = "val" if c["val"] else "train"
        for k, flip in (("fwd", c["sign"] < 0), ("rev", c["sign"] > 0)):
            cv2.imwrite(str(ds / sp / k / f"{n:05d}.jpg"), aligned_crop(image(c["it"]), c["axis"], flip))
    kw = {"device": a.device} if a.device is not None else {}
    model = YOLO(a.model)
    # 좌우 뒤집기는 앞뒤를 바꿔 버리므로 끈다. 상하 뒤집기는 괜찮다.
    model.train(data=str(ds), epochs=a.epochs, imgsz=96, batch=a.batch, workers=a.workers,
                fliplr=0.0, flipud=0.5, erasing=0.0, auto_augment=None, scale=0.2, degrees=0,
                patience=a.epochs, project=str((boot / "runs").resolve()), name="direction",
                exist_ok=True, plots=False, verbose=False, **kw)
    weights = boot / "runs" / "direction" / "weights" / "last.pt"
    if not weights.exists():
        die("학습이 끝났지만 모델 파일을 찾지 못했어요. 위의 출력을 확인하세요.")
    model = YOLO(str(weights))
    fwd = [k for k, v in model.names.items() if v == "fwd"][0]

    def p_axis_is_front(c):
        """긴 축 방향이 앞일 확률. 그대로 본 것과 180도 돌려 본 것을 함께 쓴다."""
        im = image(c["it"])
        pa = model.predict(aligned_crop(im, c["axis"], False), imgsz=96, verbose=False, **kw)[0]
        pb = model.predict(aligned_crop(im, c["axis"], True), imgsz=96, verbose=False, **kw)[0]
        return (pa.probs.data[fwd].item() + 1 - pb.probs.data[fwd].item()) / 2

    held = [c for c in good if c["val"]]
    right = sum((p_axis_is_front(c) > 0.5) == (c["sign"] > 0) for c in held)
    print(f"\n학습에 쓰지 않은 사람 점 {len(held)}개로 시험: 앞뒤를 맞힌 것 {right}개")

    filled = missed = unsure = 0
    for n, c in enumerate(todo, 1):
        if c["axis"] is None:
            missed += 1
            continue
        p = p_axis_is_front(c)
        center, u, length, _ = c["axis"]
        if p < 0.5:
            u = -u
        f, b = center + u * t_front * length, center + u * t_back * length
        conf = abs(p - 0.5) * 2
        unsure += conf < 0.6
        set_point(store, c["it"]["stem"], c["b"],
                  [min(1.0, max(0.0, float(f[0]) / c["w"])), min(1.0, max(0.0, float(f[1]) / c["h"]))],
                  [min(1.0, max(0.0, float(b[0]) / c["w"])), min(1.0, max(0.0, float(b[1]) / c["h"]))],
                  "auto", float(conf))
        filled += 1
        if n % 100 == 0:
            print(f"  {n}/{len(todo)}")
    save_points(work, store)
    print(f"자동으로 점을 찍은 차 {filled}개(그중 모델이 자신 없어 한 것 {unsure}개), "
          f"윤곽이 없어 못 찍은 차 {missed}개")
    print("다음: pose-click --review 로 확인하세요. 자신 없어 한 것부터 나와요. "
          "맞으면 SPACE, 앞뒤가 바뀌었으면 F를 누른 뒤 SPACE.")


# ---------------------------------------------------------------- 명령줄
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--src", default=str(HERE / "autolabel_work" / "merged_dataset"),
                        help="상자 라벨 데이터셋(autolabel.py merge의 결과)")
    common.add_argument("--work", default=str(HERE / "autolabel_work"),
                        help="윤곽 기록과 찍은 점을 저장할 작업 폴더")
    common.add_argument("--pose-classes", default="Car",
                        help="앞, 뒤 점을 찍을 클래스(쉼표로 구분). 나머지는 상자만 쓴다. 기본값: Car")
    common.add_argument("--sam-model", default="sam2.1_b.pt",
                        help="윤곽을 그릴 SAM 모델. 메모리가 모자라면 sam2.1_s.pt 또는 sam2.1_t.pt")
    common.add_argument("--min-fill", type=float, default=0.15,
                        help="윤곽 넓이가 상자 넓이의 이 비율보다 작으면 못 그린 것으로 본다")
    common.add_argument("--edge", type=float, default=0.005,
                        help="상자가 사진 가장자리에서 이 비율 안쪽이면 잘린 물체로 본다. 기본값 0.005")
    common.add_argument("--device", default=None, help="예: 0(GPU), cpu. 기본값: 자동")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", parents=[common], help="데이터셋 폴더 만들기")
    p.add_argument("--out", default=str(HERE), help="datasets_* 폴더를 만들 위치. 기본값: 이 파일 옆")
    p.add_argument("--tasks", default="detect,seg,obb,pose,track",
                   help="만들 종류(쉼표로 구분)")
    p.add_argument("--fps", type=float, default=2.0, help="촬영 속도(Hz). 추적 데이터에 적는다")
    p.add_argument("--redo", action="store_true", help="저장해 둔 윤곽을 버리고 전부 다시 그린다")
    p.add_argument("--copy", action="store_true", help="하드링크를 쓰지 않고 사진을 복사한다")
    p.add_argument("--no-preview", action="store_true", help="확인용 사진을 만들지 않는다")

    p = sub.add_parser("pose-click", parents=[common], help="앞, 뒤 점 찍기")
    p.add_argument("--count", type=int, default=60, help="점을 찍을 사진 수(촬영 전체에서 고르게 고른다)")
    p.add_argument("--all", action="store_true", help="모든 사진에서 찍는다")
    p.add_argument("--review", action="store_true", help="pose-auto가 찍은 점을 확인한다")
    p.add_argument("--include-cut", action="store_true", help="화면 가장자리에서 잘린 물체도 띄운다")
    p.add_argument("--by-time", action="store_true",
                   help="--review에서 자신 없는 것부터가 아니라 촬영 순서대로 띄운다")

    p = sub.add_parser("pose-auto", parents=[common], help="나머지 사진의 점을 자동으로 찍기")
    p.add_argument("--model", default="yolo11n-cls.pt", help="앞뒤를 가릴 분류 모델의 시작 모델")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--min-images", type=int, default=20, help="학습에 필요한 사람 점의 최소 개수")
    p.add_argument("--redo-odd", action="store_true",
                   help="사람이 저장한 점 가운데 두 점이 붙어 있거나 차 방향과 어긋난 것도 자동으로 다시 찍는다")

    a = ap.parse_args()
    {"build": cmd_build, "pose-click": cmd_pose_click, "pose-auto": cmd_pose_auto}[a.cmd](a)


if __name__ == "__main__":
    main()
