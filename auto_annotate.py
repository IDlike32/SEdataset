# -*- coding: utf-8 -*-
"""自动标注推理脚本 - 基于 ultralytics YOLO。
由 server.py 通过子进程调用，输出 JSON 到 stdout。
支持两种模式:
  1) inspect  : 读取模型类别名 -> {"names": {"0": "person", "1": "car"}}
  2) predict  : 对给定图片列表推理 -> {"<绝对路径>": [[cls, cx, cy, w, h, conf], ...]}

注意: 需要安装 ultralytics (pip install ultralytics)。
"""
import sys
import json
import argparse


def load_model(model_path):
    from ultralytics import YOLO
    return YOLO(str(model_path))


def inspect(model_path):
    """读取模型的类别名，直接输出 names dict。"""
    model = load_model(model_path)
    names = model.names  # dict {0: 'person', 1: 'car', ...}
    # 转为字符串 key 以便 JSON 序列化
    out = {str(k): v for k, v in names.items()}
    print(json.dumps(out, ensure_ascii=False))


def predict(payload):
    """对图片列表推理。
    payload: {
        "model": "/path/to/best.pt",
        "images": ["/abs/path/img1.jpg", ...],
        "conf": 0.25,
        "iou": 0.45,
        "imgsz": 640,
        "id_mapping": {"0": 0, "1": 1}   # 模型类别ID -> 数据集类别ID
    }
    """
    cfg = payload
    model_path = cfg["model"]
    images = cfg.get("images", [])
    conf = float(cfg.get("conf", 0.25))
    iou = float(cfg.get("iou", 0.45))
    imgsz = cfg.get("imgsz", 640)
    id_mapping = cfg.get("id_mapping", {}) or {}
    # 规范化 key 为字符串
    id_mapping = {str(k): int(v) for k, v in id_mapping.items()}

    model = load_model(model_path)
    results = {}
    for img_path in images:
        boxes_out = []
        try:
            r = model(img_path, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
        except Exception as e:
            # 单张失败不影响整体
            print(f"[warn] 推理失败 {img_path}: {e}", file=sys.stderr)
            results[img_path] = []
            continue
        # r[0].boxes: .cls / .conf / .xyxyn (归一化 xyxy)
        boxes = r[0].boxes
        if boxes is None or len(boxes) == 0:
            results[img_path] = []
            continue
        clses = boxes.cls.tolist()
        confs = boxes.conf.tolist()
        xyxyn = boxes.xyxyn.tolist()  # [[x1,y1,x2,y2], ...] 归一化
        for cls, cf, xy in zip(clses, confs, xyxyn):
            model_cls = int(cls)
            # 应用 id 映射
            if str(model_cls) in id_mapping:
                ds_cls = id_mapping[str(model_cls)]
            else:
                ds_cls = model_cls  # 未配置映射则保持原 ID
            x1, y1, x2, y2 = xy
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1
            boxes_out.append([ds_cls, cx, cy, w, h, float(cf)])
        results[img_path] = boxes_out
    print(json.dumps(results, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="YOLO 自动标注")
    parser.add_argument("mode", choices=["inspect", "predict"])
    parser.add_argument("--model", help="模型 .pt 路径 (inspect 模式)")
    parser.add_argument("--payload", help="JSON 字符串 (predict 模式)")
    args = parser.parse_args()

    if args.mode == "inspect":
        if not args.model:
            print(json.dumps({"error": "inspect 需要 --model"}), file=sys.stderr)
            sys.exit(1)
        inspect(args.model)
    elif args.mode == "predict":
        if not args.payload:
            print(json.dumps({"error": "predict 需要 --payload"}), file=sys.stderr)
            sys.exit(1)
        try:
            payload = json.loads(args.payload)
        except json.JSONDecodeError as e:
            print(json.dumps({"error": f"payload 解析失败: {e}"}), file=sys.stderr)
            sys.exit(1)
        predict(payload)


if __name__ == "__main__":
    main()
