"""rosbag 영상을 GPU YOLO로 추론해 <bag>.csv (t, seen)를 만든다. 실험 1, 2의 입력."""

import argparse
from pathlib import Path
import sys

import cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import torch
from ultralytics import YOLO

from replay import REPO, write_csv

sys.path.insert(0, str(REPO / 'src' / 'car_tracker'))
from car_tracker.yolo_car_detector import compressed_to_bgr, imgmsg_to_bgr  # noqa: E402

DEFAULT_MODEL = REPO / 'src' / 'car_tracker' / 'car_tracker' / 'best.pt'


def read_images(bag, topic):
    """(촬영 시각 초, BGR 영상)을 차례로 돌려준다."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=''),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        raise SystemExit(f'{bag}: {topic} 토픽이 없습니다. 있는 토픽: {sorted(types)}')
    msg_type = get_message(types[topic])
    decode = compressed_to_bgr if types[topic].endswith('CompressedImage') else imgmsg_to_bgr
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while reader.has_next():
        _, data, _ = reader.read_next()
        msg = deserialize_message(data, msg_type)
        image = decode(msg)
        if image is None:
            print(f'{bag}: 읽지 못한 프레임을 건너뜁니다')
            continue
        yield msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, image


def batches(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def detect(bag, args):
    model = YOLO(args.model)  # 추적 ID가 다음 녹화로 이어지지 않게 bag마다 새로 만듦
    target = args.target_class.lower()
    if target not in [str(n).lower() for n in model.names.values()]:
        raise SystemExit(f'모델에 {args.target_class} 클래스가 없습니다: {model.names}')
    opts = {'conf': args.conf, 'imgsz': args.imgsz, 'device': args.device, 'verbose': False}
    rows, t0, video = [], None, None
    for batch in batches(read_images(bag, args.topic), 1 if args.track else args.batch):
        images = [image for _, image in batch]
        if args.track:
            results = model.track(images[0], persist=True, tracker='bytetrack.yaml', **opts)
        else:
            results = model.predict(images, **opts)
        for (stamp, image), result in zip(batch, results):
            t0 = stamp if t0 is None else t0
            t = stamp - t0
            seen = any(str(result.names[int(c)]).lower() == target for c in result.boxes.cls)
            rows.append({'t': f'{t:.4f}', 'seen': int(seen)})
            if args.video:
                if video is None:
                    size = (image.shape[1], image.shape[0])
                    video = cv2.VideoWriter(
                        f'{bag}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), args.video_fps, size)
                view = result.plot()
                cv2.putText(view, f'{t:.2f}s', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 0, 255), 3)
                video.write(view)
    if video is not None:
        video.release()
    if not rows:
        raise SystemExit(f'{bag}: 영상이 없습니다')
    write_csv(f'{bag}.csv', rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bags', nargs='+', type=Path)
    p.add_argument('--topic', required=True)
    p.add_argument('--model', default=str(DEFAULT_MODEL))
    p.add_argument('--target-class', default='rc_car')
    p.add_argument('--conf', type=float, default=0.4)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--track', action='store_true', help='amr_vision_node처럼 ByteTrack 사용')
    p.add_argument('--video', action='store_true', help='시각이 적힌 확인용 mp4 저장')
    p.add_argument('--video-fps', type=float, default=30.0)
    args = p.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA GPU를 쓸 수 없습니다. nvidia-smi와 torch 설치를 확인하세요.')
    torch.backends.cudnn.enabled = False  # 팀의 검출 노드 기본값(disable_cudnn)과 같게
    print(f'장치: {args.device}', torch.cuda.get_device_name(args.device)
          if args.device.startswith('cuda') else '')
    bags = [b for b in args.bags if b.is_dir()]
    if not bags:
        raise SystemExit('bag 폴더가 없습니다')
    for bag in bags:
        detect(bag, args)


if __name__ == '__main__':
    main()
