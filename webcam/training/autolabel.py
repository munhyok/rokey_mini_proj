#!/usr/bin/env python3
"""직접 라벨링한 사진으로 작은 YOLO 모델을 학습해 나머지 사진에 상자를 자동으로 그린다.

순서
  1) prepare : Label Studio의 YOLO 내보내기를 읽어 train/val로 나누고 data.yaml을 만든다.
  2) train   : YOLO를 학습한다. best.pt가 나온다.
  3) predict : best.pt로 아직 라벨이 없는 사진을 예측한다.
  4) upload  : 예측을 Label Studio 프로젝트에 넣는다. 사람이 고친 뒤 Submit한다.

  all = 1) + 2) + 3)

예
  ~/yolo/bin/python autolabel.py all
  ~/yolo/bin/python autolabel.py upload --token <토큰> --project 1

원본 사진과 Label Studio 내보내기는 읽기만 한다. 결과는 모두 작업 폴더
(기본값: 이 파일 옆의 autolabel_work)에 만든다.
"""
import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
LS_PREFIX = re.compile(r"^[0-9a-f]{8}-")  # Label Studio가 올린 파일 이름 앞에 붙이는 문자열
MODEL_VERSION = "autolabel"
EXCLUDED = set()  # exclude.txt에 적힌, 데이터셋에서 뺄 사진 이름(확장자 제외)


DROP_BOXES = {}  # drop_boxes.txt: {사진 이름: [(클래스 이름, cx, cy), ...]} 버릴 자동 상자


def load_drop_boxes(path):
    """버릴 자동 상자 목록을 읽는다. 한 줄: 사진이름 클래스 cx cy w h (0~1 비율 좌표)"""
    path = Path(path).expanduser()
    if not path.exists():
        return
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split("#")[0].split()
        if not parts:
            continue
        try:
            stem, label = Path(parts[0]).stem, parts[1]
            nums = tuple(float(v) for v in parts[2:6])
            if len(nums) != 4:
                raise ValueError
        except (IndexError, ValueError):
            die(f"{path.name} {i}번째 줄을 읽을 수 없어요: {line}")
        DROP_BOXES.setdefault(stem, []).append((label,) + nums)


def keep_auto_boxes(stem, boxes, used=None, tol=0.02):
    """drop_boxes.txt에 적힌 자동 상자를 뺀 나머지를 돌려준다. 중심과 크기가 모두 tol 안이면 같은 상자로 본다."""
    drops = DROP_BOXES.get(stem)
    if not drops:
        return boxes
    kept = []
    for b in boxes:
        hit = next((d for d in drops if d[0] == b["label"] and all(
            abs(v - b[k]) <= tol for v, k in zip(d[1:], ("cx", "cy", "w", "h")))), None)
        if hit is None:
            kept.append(b)
        elif used is not None:
            used.add((stem,) + hit)
    return kept


def load_excluded(path):
    """제외 목록을 읽는다. 한 줄에 사진 이름 하나. # 뒤는 설명."""
    path = Path(path).expanduser()
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#")[0].strip()
        if name:
            EXCLUDED.add(Path(name).stem)
    if EXCLUDED:
        print(f"제외 목록 {path.name}: {len(EXCLUDED)}장은 쓰지 않아요.")


def die(msg):
    sys.exit("오류: " + msg)


# ---------------------------------------------------------------- 공통 도구
def frame_key(stem):
    """촬영 순서로 정렬하기 위한 키. 이름 끝의 숫자를 프레임 번호로 본다."""
    m = re.search(r"(\d+)$", stem)
    return (stem[: m.start()], int(m.group(1))) if m else (stem, -1)


def is_inside(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def find_source_images(image_dirs, exclude_dirs):
    """원본 사진을 하위 폴더까지 찾는다. {이름(확장자 제외): 경로}"""
    found = {}
    for d in image_dirs:
        d = Path(d).expanduser()
        if not d.is_dir():
            die(f"사진 폴더가 없어요: {d}")
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() not in IMG_EXT or not p.is_file():
                continue
            if any(is_inside(p, e) for e in exclude_dirs):
                continue
            if p.stem in EXCLUDED:
                continue
            if p.stem in found:
                print(f"  주의: 같은 이름의 사진이 두 곳에 있어 하나만 써요: {p}")
                continue
            found[p.stem] = p
    return found


def match_source(name, sources):
    """Label Studio 쪽 이름(앞에 임의 문자열이 붙었을 수 있음)을 원본 사진 이름과 맞춘다."""
    stem = Path(name).stem
    if stem in sources:
        return stem
    stripped = LS_PREFIX.sub("", stem)
    if stripped in sources:
        return stripped
    # 접두사 형식이 다른 경우: "-원본이름"으로 끝나는 가장 긴 것
    cands = [s for s in sources if stem.endswith("-" + s)]
    return max(cands, key=len) if cands else None


def load_state(work):
    f = work / "state.json"
    if not f.exists():
        die(f"{f} 이 없어요. 먼저 prepare를 실행하세요.")
    return json.loads(f.read_text(encoding="utf-8"))


def save_state(work, state):
    (work / "state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def need_ultralytics():
    try:
        from ultralytics import YOLO  # noqa: F401
        return YOLO
    except ImportError:
        die("ultralytics가 설치되어 있지 않아요. 아래처럼 전용 가상환경을 만들어 실행하세요.\n"
            "  python3 -m venv ~/yolo\n"
            "  ~/yolo/bin/pip install ultralytics\n"
            "  ~/yolo/bin/python autolabel.py ...")


# ---------------------------------------------------------------- 1) prepare
def open_export(export, work):
    """내보내기(zip 또는 푼 폴더)를 열어 classes.txt가 있는 폴더를 돌려준다."""
    export = Path(export).expanduser()
    if not export.exists():
        die(f"내보내기 파일이 없어요: {export}")
    if export.is_file():
        if not zipfile.is_zipfile(export):
            die(f"zip 파일이 아니에요: {export}")
        dest = work / "export"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        with zipfile.ZipFile(export) as z:
            for info in z.infolist():
                target = (dest / info.filename).resolve()
                if not is_inside(target, dest):
                    die(f"zip 안의 경로가 이상해요: {info.filename}")
            z.extractall(dest)
        export = dest
    hits = [export / "classes.txt"] if (export / "classes.txt").exists() \
        else sorted(export.rglob("classes.txt"))
    if not hits:
        die(f"{export} 안에 classes.txt가 없어요. Label Studio에서 YOLO 형식으로 내보냈는지 확인하세요.")
    return hits[0].parent


def read_label_file(path, n_classes):
    """YOLO 라벨 파일을 검사하며 읽는다. 줄 목록을 돌려준다."""
    lines = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            cls = int(parts[0])
            nums = [float(v) for v in parts[1:]]
        except ValueError:
            die(f"{path.name} {i}번째 줄을 읽을 수 없어요: {line}")
        if len(nums) != 4:
            die(f"{path.name} {i}번째 줄이 상자 형식(값 5개)이 아니에요. "
                "Label Studio에서 사각형(Bounding Box)으로 라벨링하고 'YOLO'로 내보냈는지 확인하세요.")
        if not 0 <= cls < n_classes:
            die(f"{path.name} {i}번째 줄의 클래스 번호 {cls}가 classes.txt 범위를 벗어나요.")
        lines.append(line.strip())
    return lines


def time_groups(stems, segments, gap=5, min_limit=1):
    """촬영 순서대로 묶음을 만든다. 프레임 번호가 gap보다 크게 벌어진 곳에서 끊고,
    그래도 긴 묶음은 전체의 1/segments 장수를 넘지 않게 더 자른다."""
    stems = sorted(stems, key=frame_key)
    n = len(stems)
    runs = [[stems[0]]]
    for prev, cur in zip(stems, stems[1:]):
        (p0, f0), (p1, f1) = frame_key(prev), frame_key(cur)
        if p0 == p1 and f1 - f0 <= gap:
            runs[-1].append(cur)
        else:
            runs.append([cur])
    limit = max(min_limit, -(-n // max(2, segments)))  # 한 묶음의 최대 장수
    groups = []
    for r in runs:
        k = -(-len(r) // limit)
        groups += [r[round(i * len(r) / k):round((i + 1) * len(r) / k)] for i in range(k)]
    return groups


def split_by_time(stems, val_ratio, segments, gap=5):
    """촬영 순서대로 묶음을 만들고, 일정한 간격의 묶음을 통째로 val로 보낸다.

    연속 촬영이라 바로 옆 사진은 거의 같다. 무작위로 나누면 같은 장면이 train과 val에
    함께 들어가 val 점수가 부풀려진다. 그래서 프레임 번호가 gap보다 크게 벌어진 곳에서
    먼저 끊고, 그래도 긴 묶음은 더 잘라 묶음 단위로 나눈다.
    """
    n = len(stems)
    groups = time_groups(stems, segments, gap)
    if len(groups) < 2:
        die("라벨 있는 사진이 너무 적어 train과 val로 나눌 수 없어요.")

    def pick(n_val):
        step = len(groups) / n_val
        return {min(len(groups) - 1, int(step * (k + 0.5))) for k in range(n_val)}

    n_val = max(1, round(len(groups) * val_ratio))
    val_idx = pick(n_val)
    while sum(len(groups[i]) for i in val_idx) < 0.75 * val_ratio * n and n_val < len(groups) - 1:
        n_val += 1
        val_idx = pick(n_val)
    train, val = [], []
    for i, g in enumerate(groups):
        (val if i in val_idx else train).extend(g)
    return train, val


def read_human_labels(a, work, min_count=10):
    """내보내기에서 사람이 만든 라벨을 읽는다. (클래스, {이름: (사진, 라벨 줄)}, 원본 사진, 못 찾은 수)"""
    if a.export is None:
        zips = sorted((HERE.parent / "YOLO_dataset").glob("*.zip"), key=lambda p: p.stat().st_mtime)
        if not zips:
            die(f"{HERE.parent / 'YOLO_dataset'} 에 zip이 없어요. --export로 내보내기 파일을 알려 주세요.")
        a.export = str(zips[-1])
    print(f"내보내기: {a.export}")
    root = open_export(a.export, work)
    classes = [c.strip() for c in (root / "classes.txt").read_text(encoding="utf-8").splitlines()
               if c.strip()]
    if not classes:
        die("classes.txt가 비어 있어요.")
    print(f"클래스(classes.txt 순서): {classes}")

    labels_dir = root / "labels"
    if not labels_dir.is_dir():
        die(f"{root} 안에 labels 폴더가 없어요.")
    label_files = sorted(labels_dir.glob("*.txt"))
    if not label_files:
        die("labels 폴더에 라벨 파일이 없어요. 라벨링하고 Submit한 사진이 있는지 확인하세요.")

    export_orig = Path(a.export).expanduser()
    exclude = [work, root] + ([export_orig] if export_orig.is_dir() else [])
    sources = find_source_images(a.images, exclude)
    print(f"원본 사진: {len(sources)}장")
    export_images = {p.stem: p for p in (root / "images").rglob("*")
                     if p.suffix.lower() in IMG_EXT} if (root / "images").is_dir() else {}

    labeled = {}  # 원본 이름 -> (사진 경로, 라벨 줄들)
    unmatched = 0
    for lf in label_files:
        lines = read_label_file(lf, len(classes))
        if match_source(lf.stem, EXCLUDED) is not None:
            continue  # 제외 목록에 있는 사진의 라벨
        src = match_source(lf.stem, sources)
        if src is not None:
            key, img = src, sources[src]
        elif lf.stem in export_images:  # 원본 폴더에는 없지만 내보내기 안에 사진이 있음
            key, img = LS_PREFIX.sub("", lf.stem), export_images[lf.stem]
        else:
            unmatched += 1
            print(f"  주의: 라벨 {lf.name}에 맞는 사진을 찾지 못해 건너뛰어요.")
            continue
        if key in labeled:
            print(f"  주의: {key}의 라벨이 두 개예요. 처음 것만 써요.")
            continue
        labeled[key] = (img, lines)
    if len(labeled) < min_count:
        die(f"사진과 짝이 맞는 라벨이 {len(labeled)}장뿐이에요. --images로 원본 사진 폴더를 알려 주세요.")
    return classes, labeled, sources, unmatched


def cmd_prepare(a):
    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    classes, labeled, sources, unmatched = read_human_labels(a, work)
    train, val = split_by_time(labeled.keys(), a.val_ratio, a.segments)

    ds = work / "dataset"
    if ds.exists():
        shutil.rmtree(ds)
    counts = {}
    for split, stems in (("train", train), ("val", val)):
        (ds / "images" / split).mkdir(parents=True)
        (ds / "labels" / split).mkdir(parents=True)
        per_class = [0] * len(classes)
        empty = 0
        for s in stems:
            img, lines = labeled[s]
            shutil.copy2(img, ds / "images" / split / (s + img.suffix.lower()))
            (ds / "labels" / split / (s + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            for ln in lines:
                per_class[int(ln.split()[0])] += 1
            empty += not lines
        counts[split] = (len(stems), per_class, empty)

    yaml = [f"path: {json.dumps(str(ds.resolve()), ensure_ascii=False)}",
            "train: images/train", "val: images/val", "names:"]
    yaml += [f"  {i}: {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(classes)]
    (ds / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    remaining = sorted((s for s in sources if s not in labeled), key=frame_key)
    save_state(work, {
        "classes": classes,
        "labeled": sorted(labeled, key=frame_key),
        "remaining": [str(sources[s]) for s in remaining],
    })

    print(f"\n라벨 있는 사진 {len(labeled)}장을 촬영 시간 구간별로 나눴어요.")
    for split in ("train", "val"):
        n, per_class, empty = counts[split]
        detail = ", ".join(f"{c} 상자 {k}개" for c, k in zip(classes, per_class))
        print(f"  {split:5s}: {n}장 ({detail}, 상자 없는 사진 {empty}장)")
    for split in ("train", "val"):
        for c, k in zip(classes, counts[split][1]):
            if k == 0:
                print(f"  주의: {split}에 {c} 상자가 하나도 없어요. {c}가 나오는 사진을 더 라벨링하세요.")
    if unmatched:
        print(f"  주의: 사진을 못 찾은 라벨 {unmatched}개")
    print(f"아직 라벨이 없는 사진: {len(remaining)}장")
    print(f"data.yaml: {ds / 'data.yaml'}")


# ---------------------------------------------------------------- merge
def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


COLORS = [(40, 60, 255), (0, 200, 230), (255, 140, 0), (60, 200, 60), (220, 60, 220)]


def draw_preview(img_path, lines, classes, caption, dest):
    """라벨 상자를 사진 위에 그려 저장한다. 눈으로 확인하는 용도."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # 오래된 Pillow
        font = ImageFont.load_default()
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        for ln in lines:
            c, cx, cy, bw, bh = ln.split()
            c = int(c)
            x0, y0 = (float(cx) - float(bw) / 2) * w, (float(cy) - float(bh) / 2) * h
            x1, y1 = x0 + float(bw) * w, y0 + float(bh) * h
            col = COLORS[c % len(COLORS)]
            d.rectangle([x0, y0, x1, y1], outline=col, width=3)
            tb = d.textbbox((x0, y0), classes[c], font=font, anchor="lb")
            d.rectangle(tb, fill=col)
            d.text((x0, y0), classes[c], fill=(255, 255, 255), font=font, anchor="lb")
        tb = d.textbbox((8, 8), caption, font=font)
        d.rectangle([tb[0] - 4, tb[1] - 4, tb[2] + 4, tb[3] + 4], fill=(0, 0, 0))
        d.text((8, 8), caption, fill=(255, 255, 255), font=font)
        im.save(dest, quality=85)


def cmd_merge(a):
    """사람 라벨(내보내기)과 자동 라벨(predict 결과)을 합쳐 학습용 폴더를 만든다."""
    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    classes, human, sources, _ = read_human_labels(a, work, min_count=1)

    auto = {}
    pf = work / "predictions" / "predictions.json"
    if pf.exists():
        pred = json.loads(pf.read_text(encoding="utf-8"))
        if pred["classes"] != classes:
            die(f"자동 라벨의 클래스 {pred['classes']}가 classes.txt {classes}와 달라요. "
                "all을 다시 실행하세요.")
        used = set()
        for it in pred["items"]:
            if it["stem"] in sources and it["stem"] not in human:
                auto[it["stem"]] = [
                    f"{classes.index(b['label'])} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
                    for b in keep_auto_boxes(it["stem"], it["boxes"], used)
                    if b["conf"] >= a.min_conf]
        n_drop = sum(len(v) for v in DROP_BOXES.values())
        if n_drop:
            print(f"drop_boxes.txt: 틀린 자동 상자 {len(used)}개를 버렸어요." +
                  (f" 목록의 {n_drop - len(used)}개는 맞는 상자를 찾지 못했어요."
                   if n_drop != len(used) else ""))
    else:
        print("  주의: 자동 라벨(predictions.json)이 없어 사람 라벨만으로 만들어요.")

    # 해상도가 다른 사진은 섞지 않는다
    try:
        sizes = {s: image_size(human[s][0] if s in human else sources[s])
                 for s in list(human) + list(auto)}
    except ImportError:
        die("Pillow가 없어요. ultralytics를 설치한 가상환경(~/yolo/bin/python)으로 실행하세요.")
    if a.size:
        want = tuple(int(v) for v in a.size.lower().split("x"))
    else:
        tally = {}
        for v in sizes.values():
            tally[v] = tally.get(v, 0) + 1
        want = max(tally, key=tally.get)
    other = sorted(s for s, v in sizes.items() if v != want)
    for s in other:
        human.pop(s, None), auto.pop(s, None)
    print(f"해상도 {want[0]}x{want[1]} 사진만 써요." +
          (f" 다른 해상도 {len(other)}장은 뺐어요(--size로 바꿀 수 있어요)." if other else ""))
    if not human:
        die("이 해상도에는 사람이 확인한 라벨이 없어요.")

    # 사람 라벨과 자동 라벨을 가리지 않고, 촬영 시간 묶음 단위로 train:val:test를 나눈다.
    # 묶음을 차례로 보면서 목표 비율에 가장 모자란 쪽에 넣으므로 val과 test가 촬영 전체에 퍼진다.
    want_frac = {"val": a.val_ratio, "test": a.test_ratio,
                 "train": 1 - a.val_ratio - a.test_ratio}
    split_of, count, seen = {}, {"train": 0, "val": 0, "test": 0}, 0
    for g in time_groups(list(human) + list(auto), a.segments):
        seen += len(g)
        split = max(("train", "val", "test"), key=lambda k: want_frac[k] * seen - count[k])
        count[split] += len(g)
        for s in g:
            split_of[s] = split
    # --gap을 주면 val, test 묶음 경계에 붙은 train 사진(거의 같은 장면)을 뺀다
    excluded = []
    if a.gap > 0:
        held = {}
        for s, sp in split_of.items():
            if sp != "train":
                pre, fr = frame_key(s)
                held.setdefault(pre, []).append(fr)
        for s in [s for s, sp in split_of.items() if sp == "train"]:
            pre, fr = frame_key(s)
            if any(abs(fr - x) <= a.gap for x in held.get(pre, [])):
                excluded.append(s)
                del split_of[s]

    out = Path(a.out).expanduser() if a.out else work / "merged_dataset"
    marker = out / "labels_source.csv"
    if out.exists() and any(out.iterdir()):
        if not marker.exists():
            die(f"{out} 에 다른 파일이 있어요. 비어 있는 폴더나 새 이름을 --out으로 주세요.")
        shutil.rmtree(out)
    for sp in ("train", "val", "test"):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    if not a.no_preview:
        (out / "preview").mkdir()
    rows = ["name,split,label_source,boxes"]
    stat = {sp: {"human": 0, "auto": 0} for sp in ("train", "val", "test")}
    for s in sorted(split_of, key=frame_key):
        sp = split_of[s]
        if s in human:
            img, lines, src = human[s][0], human[s][1], "human"
        else:
            img, lines, src = sources[s], auto[s], "auto"
        shutil.copy2(img, out / "images" / sp / (s + img.suffix.lower()))
        (out / "labels" / sp / (s + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append(f"{s},{sp},{src},{len(lines)}")
        stat[sp][src] += 1
        if not a.no_preview:
            kind = "human label" if src == "human" else "AUTO label"
            draw_preview(img, lines, classes, f"{sp} / {kind} / {len(lines)} boxes",
                         out / "preview" / (s + ".jpg"))
    rows += [f"{s},excluded,{'human' if s in human else 'auto'},"
             f"{len(human[s][1]) if s in human else len(auto[s])}"
             for s in sorted(excluded, key=frame_key)]
    review = [f"{split_of[s]}/{s}" for s in sorted(split_of, key=frame_key)
              if split_of[s] != "train" and s not in human]
    (out / "unchecked_val_test.txt").write_text("\n".join(review) + "\n", encoding="utf-8")
    marker.write_text("\n".join(rows) + "\n", encoding="utf-8")
    yaml = [f"path: {json.dumps(str(out.resolve()), ensure_ascii=False)}",
            "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(classes)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    print(f"\n합친 폴더: {out}")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}: {sum(stat[sp].values())}장 "
              f"(사람이 확인한 라벨 {stat[sp]['human']}장, 자동 라벨 {stat[sp]['auto']}장)")
    if excluded:
        print(f"  뺀 사진: {len(excluded)}장 (val, test 사진과 {a.gap}프레임 안쪽이라 거의 같은 장면)")
    n_all = len(split_of)
    print("  비율 train:val:test = " + " : ".join(
        f"{sum(stat[sp].values()) / n_all * 10:.1f}" for sp in ("train", "val", "test")))
    left = len(sources) - len(split_of) - len(excluded) - len(other)
    if left > 0:
        print(f"  라벨이 없어 넣지 않은 사진: {left}장")
    if not a.no_preview:
        print(f"  상자를 그린 확인용 사진(전부): {out / 'preview'}")
    print(f"  어느 사진이 자동 라벨인지: {marker}")
    print(f"  data.yaml: {out / 'data.yaml'}")
    if review:
        print(f"  사람이 확인하지 않은 val, test 사진 {len(review)}장 목록: {out / 'unchecked_val_test.txt'}")
        print("주의: 자동 라벨은 사람이 확인하지 않은 것이에요. val과 test의 자동 라벨이 틀리면 점수도 틀려요.")


# ---------------------------------------------------------------- 2) train
def cmd_train(a):
    work = Path(a.work).expanduser()
    load_state(work)
    data = work / "dataset" / "data.yaml"
    YOLO = need_ultralytics()
    import torch
    device = a.device
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("GPU를 쓸 수 없어 CPU로 학습해요. 사진 수십 장이면 보통 10~30분 걸려요.")
    else:
        print(f"GPU로 학습해요: {torch.cuda.get_device_name(0)}")
    model = YOLO(a.model)
    model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
                patience=a.patience, project=str((work / "runs").resolve()), name="autolabel",
                exist_ok=True, workers=a.workers, plots=True)
    best = work / "runs" / "autolabel" / "weights" / "best.pt"
    if not best.exists():
        die("학습이 끝났지만 best.pt를 찾지 못했어요. 위의 출력을 확인하세요.")
    print(f"\n학습 완료: {best}")
    print("위 표의 mAP50이 val 사진에서의 정확도예요. 0.8 아래면 자동 라벨을 많이 고쳐야 해요.")


# ---------------------------------------------------------------- 3) predict
def cmd_predict(a):
    work = Path(a.work).expanduser()
    state = load_state(work)
    classes = state["classes"]
    weights = Path(a.weights).expanduser() if a.weights else \
        work / "runs" / "autolabel" / "weights" / "best.pt"
    if not weights.exists():
        die(f"모델 파일이 없어요: {weights}  먼저 train을 실행하세요.")
    todo = [p for p in state["remaining"] if Path(p).stem not in EXCLUDED]
    images = [p for p in todo if Path(p).exists()]
    missing = len(todo) - len(images)
    if missing:
        print(f"  주의: 사진 {missing}장이 prepare 때의 위치에 없어요. 사진을 옮겼다면 prepare부터 다시 하세요.")
    if not images:
        die("예측할 사진이 없어요.")
    YOLO = need_ultralytics()
    import cv2
    model = YOLO(str(weights))
    names = model.names
    if [names[i] for i in sorted(names)] != classes:
        die(f"모델의 클래스 {names}가 classes.txt {classes}와 달라요. prepare와 train을 다시 하세요.")

    out = work / "predictions"
    if out.exists():
        shutil.rmtree(out)
    (out / "labels").mkdir(parents=True)
    (out / "preview").mkdir()
    preview_every = max(1, len(images) // a.preview) if a.preview else 0

    items, n_boxes, n_empty = [], 0, 0
    per_class = [0] * len(classes)
    def run():
        # 경로 목록을 한꺼번에 주면 모든 사진이 한 묶음으로 GPU에 올라가 메모리가 모자란다.
        for k in range(0, len(images), 16):
            yield from model.predict(source=images[k:k + 16], conf=a.conf, imgsz=a.imgsz,
                                     device=a.device, verbose=False)

    for i, r in enumerate(run()):
        p = Path(r.path)
        h, w = r.orig_shape
        boxes, lines = [], []
        for cls, conf, (cx, cy, bw, bh) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                              r.boxes.xywhn.tolist()):
            cls = int(cls)
            boxes.append({"label": classes[cls], "conf": round(conf, 4),
                          "cx": cx, "cy": cy, "w": bw, "h": bh})
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            per_class[cls] += 1
        (out / "labels" / (p.stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        items.append({"stem": p.stem, "path": str(p), "width": w, "height": h, "boxes": boxes})
        n_boxes += len(boxes)
        n_empty += not boxes
        if preview_every and i % preview_every == 0:
            cv2.imwrite(str(out / "preview" / (p.stem + ".jpg")), r.plot())
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(images)}")

    (out / "predictions.json").write_text(json.dumps(
        {"classes": classes, "conf": a.conf, "weights": str(weights), "items": items},
        ensure_ascii=False), encoding="utf-8")
    detail = ", ".join(f"{c} {k}개" for c, k in zip(classes, per_class))
    print(f"\n{len(items)}장 예측 완료. 상자 {n_boxes}개 ({detail}), 상자 없는 사진 {n_empty}장")
    print(f"  YOLO 라벨: {out / 'labels'}")
    print(f"  미리 보기: {out / 'preview'}  (상자가 그려진 사진 몇 장. 먼저 눈으로 확인하세요)")
    print("다음: ~/yolo/bin/python autolabel.py upload --token <토큰> --project <프로젝트 번호>")


# ---------------------------------------------------------------- 4) upload
class LabelStudio:
    def __init__(self, url, token):
        try:
            import requests
        except ImportError:
            die("requests가 없어요. pip install requests")
        self.url = url.rstrip("/")
        self.s = requests.Session()
        self.token = token
        if token.count(".") == 2:  # Personal Access Token(JWT): 짧은 수명의 access 토큰으로 바꿔 쓴다
            self.refresh()
        else:  # Legacy Token
            self.s.headers["Authorization"] = "Token " + token

    def refresh(self):
        r = self.s.post(self.url + "/api/token/refresh", json={"refresh": self.token}, timeout=30)
        if r.status_code != 200:
            die(f"토큰이 받아들여지지 않았어요({r.status_code}). Label Studio의 Account & Settings에서 "
                "토큰을 다시 복사하세요.")
        self.s.headers["Authorization"] = "Bearer " + r.json()["access"]

    def call(self, method, path, **kw):
        kw.setdefault("timeout", 120)
        try:
            r = self.s.request(method, self.url + path, **kw)
            if r.status_code == 401 and self.token.count(".") == 2:
                self.refresh()
                r = self.s.request(method, self.url + path, **kw)
        except OSError as e:
            die(f"Label Studio에 연결하지 못했어요({self.url}). 실행 중인지 확인하세요.\n  {e}")
        if r.status_code == 401:
            die("토큰이 받아들여지지 않았어요(401). 토큰을 다시 복사하세요.")
        if r.status_code >= 400:
            die(f"{method} {path} 실패({r.status_code}): {r.text[:300]}")
        return r.json() if r.content else None

    def tasks(self, project):
        out, page = [], 1
        while True:
            d = self.call("GET", "/api/tasks", params={
                "project": project, "page": page, "page_size": 200, "fields": "all"})
            batch = d["tasks"] if isinstance(d, dict) else d
            out += batch
            total = d.get("total", 0) if isinstance(d, dict) else 0
            if not batch or len(out) >= total:
                return out
            page += 1


def parse_label_config(xml_text):
    """라벨 설정에서 사각형 라벨 태그와 그림 태그를 찾는다."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_text)
    images = {e.get("name"): e.get("value", "").lstrip("$") for e in root.iter("Image")}
    for e in root.iter("RectangleLabels"):
        to_name = e.get("toName")
        if to_name in images:
            labels = [x.get("value") for x in e.iter("Label")]
            return e.get("name"), to_name, images[to_name], labels
    die("이 프로젝트의 라벨 설정에 사각형 라벨(RectangleLabels)이 없어요. "
        "Object Detection with Bounding Boxes 템플릿인지 확인하세요.")


def cmd_upload(a):
    work = Path(a.work).expanduser()
    pf = work / "predictions" / "predictions.json"
    if not pf.exists():
        die(f"{pf} 이 없어요. 먼저 predict를 실행하세요.")
    pred = json.loads(pf.read_text(encoding="utf-8"))
    items = {it["stem"]: it for it in pred["items"] if it["stem"] not in EXCLUDED}

    ls = LabelStudio(a.url, a.token)
    project = ls.call("GET", f"/api/projects/{a.project}")
    from_name, to_name, data_key, labels = parse_label_config(project["label_config"])
    print(f"프로젝트: {project.get('title')}  (라벨 {labels})")
    unknown = [c for c in pred["classes"] if c not in labels]
    if unknown:
        die(f"프로젝트에 없는 라벨이에요: {unknown}")

    def scan():
        """프로젝트의 작업을 예측한 사진 이름과 맞춘다."""
        todo, annotated, has_pred = {}, 0, 0
        for t in ls.tasks(a.project):
            name = str(t.get("data", {}).get(data_key, "")).split("?")[0].rsplit("/", 1)[-1]
            stem = match_source(name, items)
            if stem is None:
                continue
            if t.get("total_annotations", 0) or t.get("cancelled_annotations", 0) \
                    or t.get("annotations"):
                annotated += 1  # 사람이 이미 손댄 사진은 건드리지 않는다
                todo.pop(stem, None)
                items_done.add(stem)
                continue
            if stem in items_done:
                continue
            if t.get("total_predictions", 0) or t.get("predictions"):
                has_pred += 1
                if not a.replace:
                    items_done.add(stem)
                    continue
            todo[stem] = t
        return todo, annotated, has_pred

    items_done = set()
    todo, annotated, has_pred = scan()
    absent = [s for s in items if s not in todo and s not in items_done]
    print(f"예측한 사진 {len(items)}장 가운데: 프로젝트에 있고 넣을 수 있는 것 {len(todo)}장, "
          f"사람이 이미 라벨링한 것 {annotated}장, 이미 예측이 있는 것 {has_pred}장, "
          f"프로젝트에 아직 없는 것 {len(absent)}장")

    if absent and not a.no_add:
        if not a.yes:
            ans = input(f"프로젝트에 없는 사진 {len(absent)}장을 올릴까요? [y/N] ").strip().lower()
            if ans != "y":
                absent = []
        paths = [Path(items[s]["path"]) for s in absent]
        gone = [p for p in paths if not p.exists()]
        if gone:
            die(f"사진 {len(gone)}장이 제자리에 없어요. 예: {gone[0]}")
        for i in range(0, len(paths), 25):
            batch = paths[i:i + 25]
            files = [(p.name, (p.name, p.read_bytes(), "image/jpeg")) for p in batch]
            ls.call("POST", f"/api/projects/{a.project}/import", files=files, timeout=600)
            print(f"  사진 올림 {min(i + 25, len(paths))}/{len(paths)}")
        if paths:
            todo, annotated, has_pred = scan()

    if not todo:
        print("넣을 예측이 없어요.")
        return
    if not a.yes:
        ans = input(f"{len(todo)}장에 자동 상자를 넣을까요? [y/N] ").strip().lower()
        if ans != "y":
            print("그만뒀어요.")
            return

    n = 0
    for stem, t in sorted(todo.items(), key=lambda kv: frame_key(kv[0])):
        it = items[stem]
        if a.replace:
            for p in t.get("predictions") or []:
                pid = p["id"] if isinstance(p, dict) else p
                ls.call("DELETE", f"/api/predictions/{pid}")
        result = []
        boxes = keep_auto_boxes(stem, it["boxes"])
        for k, b in enumerate(boxes):
            result.append({
                "id": f"auto{k}", "type": "rectanglelabels",
                "from_name": from_name, "to_name": to_name,
                "original_width": it["width"], "original_height": it["height"],
                "image_rotation": 0, "score": b["conf"],
                "value": {"x": max(0.0, (b["cx"] - b["w"] / 2) * 100),
                          "y": max(0.0, (b["cy"] - b["h"] / 2) * 100),
                          "width": min(100.0, b["w"] * 100), "height": min(100.0, b["h"] * 100),
                          "rotation": 0, "rectanglelabels": [b["label"]]},
            })
        score = min((b["conf"] for b in boxes), default=0.0)
        ls.call("POST", "/api/predictions", json={
            "task": t["id"], "result": result, "score": score, "model_version": MODEL_VERSION})
        n += 1
        if n % 100 == 0:
            print(f"  {n}/{len(todo)}")
    # 작업을 열면 예측이 미리 그려지도록 프로젝트 설정을 맞춘다
    ls.call("PATCH", f"/api/projects/{a.project}",
            json={"show_collab_predictions": True, "model_version": MODEL_VERSION})
    print(f"\n{n}장에 자동 상자를 넣었어요. Label Studio에서 사진을 열어 틀린 상자만 고치고 Submit하세요.")
    print("상자가 없어야 하는 사진(사람만 있는 사진 등)도 그대로 Submit하면 배경 사진으로 쓰여요.")


# ---------------------------------------------------------------- 명령줄
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work", default=str(HERE / "autolabel_work"),
                        help="결과를 만들 작업 폴더")
    common.add_argument("--exclude-file", default=str(HERE / "exclude.txt"),
                        help="데이터셋에서 뺄 사진 이름 목록. 기본값: 이 파일 옆의 exclude.txt")
    common.add_argument("--drop-boxes-file", default=str(HERE / "drop_boxes.txt"),
                        help="버릴 자동 상자 목록. 기본값: 이 파일 옆의 drop_boxes.txt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_prepare(p):
        p.add_argument("--export", default=None,
                       help="Label Studio YOLO 내보내기(zip 파일 또는 푼 폴더). "
                            "기본값: ../YOLO_dataset 안의 가장 새 zip")
        p.add_argument("--images", nargs="+", default=[str(HERE / "dataset")],
                       help="원본 사진 폴더(하위 폴더 포함). 기본값: 이 파일 옆의 dataset")
        p.add_argument("--val-ratio", type=float, default=0.2, help="val 비율")
        p.add_argument("--segments", type=int, default=10, help="촬영 순서로 나눌 구간 수")

    def add_train(p):
        p.add_argument("--model", default="yolov8n.pt", help="시작 모델")
        p.add_argument("--epochs", type=int, default=100)
        p.add_argument("--patience", type=int, default=30, help="나아지지 않으면 일찍 멈출 epoch 수")
        p.add_argument("--batch", type=int, default=16)
        p.add_argument("--workers", type=int, default=4)

    def add_predict(p):
        p.add_argument("--weights", help="기본값: 작업 폴더의 best.pt")
        p.add_argument("--conf", type=float, default=0.25, help="이 값보다 확신이 낮은 상자는 버린다")
        p.add_argument("--preview", type=int, default=20, help="상자를 그려 저장할 미리 보기 장수")

    def add_shared(p):
        p.add_argument("--imgsz", type=int, default=640)
        p.add_argument("--device", default=None, help="예: 0(GPU), cpu. 기본값: 자동")

    p = sub.add_parser("prepare", parents=[common], help="train/val 나누기와 data.yaml")
    add_prepare(p)
    p = sub.add_parser("train", parents=[common], help="YOLO 학습")
    add_train(p), add_shared(p)
    p = sub.add_parser("predict", parents=[common], help="나머지 사진 예측")
    add_predict(p), add_shared(p)
    p = sub.add_parser("all", parents=[common], help="prepare + train + predict")
    add_prepare(p), add_train(p), add_predict(p), add_shared(p)
    p = sub.add_parser("merge", parents=[common],
                       help="사람 라벨과 자동 라벨을 합쳐 학습용 폴더(train/val/test) 만들기")
    add_prepare(p)
    p.add_argument("--test-ratio", type=float, default=0.1, help="test 비율")
    p.add_argument("--gap", type=int, default=0,
                   help="val, test 사진과 이 프레임 수 안쪽인 train 사진을 뺀다. 기본값 0: 빼지 않음")
    p.set_defaults(segments=30)
    p.add_argument("--min-conf", type=float, default=0.0, help="이 값보다 확신이 낮은 자동 상자는 버린다")
    p.add_argument("--size", default=None, help="쓸 사진 해상도. 예: 640x480. 기본값: 가장 많은 해상도")
    p.add_argument("--out", default=None, help="만들 폴더. 기본값: 작업 폴더의 merged_dataset")
    p.add_argument("--no-preview", action="store_true", help="상자를 그린 확인용 사진을 만들지 않는다")
    p = sub.add_parser("upload", parents=[common], help="예측을 Label Studio에 넣기")
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--token", required=True, help="Label Studio의 Account & Settings에 있는 토큰")
    p.add_argument("--project", type=int, required=True, help="프로젝트 번호(주소의 /projects/N)")
    p.add_argument("--replace", action="store_true", help="이미 있는 예측을 지우고 새로 넣는다")
    p.add_argument("--no-add", action="store_true", help="프로젝트에 없는 사진은 올리지 않는다")
    p.add_argument("--yes", action="store_true", help="묻지 않고 진행")

    a = ap.parse_args()
    load_excluded(a.exclude_file)
    load_drop_boxes(a.drop_boxes_file)
    if a.cmd == "all":
        cmd_prepare(a), cmd_train(a), cmd_predict(a)
    else:
        {"prepare": cmd_prepare, "merge": cmd_merge, "train": cmd_train, "predict": cmd_predict,
         "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    main()
