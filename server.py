# -*- coding: utf-8 -*-
"""YOLO 数据标注后端 - 仅实现文件读写等基础 IO 操作。
基于 Python 标准库 http.server，无需第三方依赖。
前端负责所有标注逻辑，后端仅负责磁盘读写、文件服务、网络图片下载。
"""
import os
import re
import sys
import json
import shutil
import subprocess
import urllib.request
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# 工作区根目录（dataset 所在目录）
ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
AUTO_ANNOTATE = ROOT / "auto_annotate.py"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PORT = 8000

# 运行 auto_annotate.py 的解释器：必须安装 ultralytics。
# 解析顺序: 环境变量 YOLO_PYTHON -> 常见 conda env(yolov11) 路径 -> sys.executable
def _resolve_yolo_python():
    env_path = os.environ.get("YOLO_PYTHON", "").strip().strip('"')
    if env_path and Path(env_path).is_file():
        return env_path
    candidates = [
        r"C:\ProgramData\anaconda3\envs\yolov11\python.exe",
        r"C:\ProgramData\miniconda3\envs\yolov11\python.exe",
        str(Path.home() / "anaconda3" / "envs" / "yolov11" / "python.exe"),
        str(Path.home() / "miniconda3" / "envs" / "yolov11" / "python.exe"),
    ]
    for p in candidates:
        if Path(p).is_file():
            return p
    return sys.executable

YOLO_PYTHON = _resolve_yolo_python()


class Paths:
    """数据集路径，运行时可变（支持切换数据集根目录）。"""
    def __init__(self, dataset):
        self.set_dataset(dataset)

    def set_dataset(self, dataset):
        self.dataset = Path(dataset)
        self.images_dir = self.dataset / "images"
        self.labels_dir = self.dataset / "labels"
        self.data_yaml = self.dataset / "data.yaml"


paths = Paths(ROOT / "dataset")
# 兼容旧代码中直接引用 DATASET/IMAGES_DIR/... 的部分
DATASET = paths.dataset
IMAGES_DIR = paths.images_dir
LABELS_DIR = paths.labels_dir
DATA_YAML = paths.data_yaml


def refresh_paths():
    global DATASET, IMAGES_DIR, LABELS_DIR, DATA_YAML
    DATASET = paths.dataset
    IMAGES_DIR = paths.images_dir
    LABELS_DIR = paths.labels_dir
    DATA_YAML = paths.data_yaml


def set_dataset_root(root):
    paths.set_dataset(root)
    refresh_paths()


# ---------- 自动标注子进程 ----------
def run_auto_annotate(args, timeout=600):
    """调用 auto_annotate.py 子进程，返回 (ok, result)。
    result 为解析后的 JSON，或在失败时为错误信息字符串。"""
    import subprocess
    # 用带 ultralytics 的解释器运行；默认 sys.executable 通常无 ultralytics
    cmd = [YOLO_PYTHON, str(AUTO_ANNOTATE)] + args
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "推理超时"
    except Exception as e:
        return False, f"启动失败: {e}"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return False, err or f"退出码 {proc.returncode}"
    out = proc.stdout.strip()
    if not out:
        return False, "无输出"
    try:
        return True, json.loads(out)
    except json.JSONDecodeError:
        return False, f"输出非 JSON: {out[:200]}"


# ---------- 基础 IO 工具 ----------
def list_images(split):
    """列出某个 split（train/val）下的所有图片文件名。"""
    d = IMAGES_DIR / split
    if not d.exists():
        return []
    files = [f.name for f in d.iterdir()
             if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    files.sort()
    return files


def has_label(split, name):
    """检查某图片是否有非空的标注文件。"""
    p = label_path(split, name)
    if not p.exists():
        return False
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return True
    return False


def labeled_images(split):
    """返回某 split 下所有已标注的图片文件名集合。"""
    d = IMAGES_DIR / split
    if not d.exists():
        return []
    out = []
    for name in list_images(split):
        if has_label(split, name):
            out.append(name)
    return out


def image_path(split, name):
    return IMAGES_DIR / split / name


def label_path(split, name):
    # name 可能有图片后缀，label 用 .txt
    stem = Path(name).stem
    return LABELS_DIR / split / f"{stem}.txt"


def read_labels(split, name):
    """读取 YOLO 标签文件，返回 [[cls, cx, cy, w, h], ...]"""
    p = label_path(split, name)
    if not p.exists():
        return []
    boxes = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                try:
                    cls = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:5])
                    boxes.append([cls, cx, cy, w, h])
                except ValueError:
                    continue
    return boxes


def write_labels(split, name, boxes):
    """写入 YOLO 标签文件。"""
    p = label_path(split, name)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    (LABELS_DIR / split).mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for b in boxes:
            cls = int(b[0])
            cx, cy, w, h = (float(x) for x in b[1:5])
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def parse_yaml_classes():
    """从 data.yaml 解析 names 段，返回 [(id, name), ...]"""
    if not DATA_YAML.exists():
        return []
    classes = {}
    in_names = False
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("names:"):
                in_names = True
                continue
            if in_names:
                # 退出 names 段（顶格且非空且非注释）
                if line and not line[0].isspace() and not stripped.startswith("#"):
                    in_names = False
                    continue
                m = re.match(r'(\d+):\s*(.+)', stripped)
                if m:
                    classes[int(m.group(1))] = m.group(2).strip().strip('"\'')
    return [classes[k] for k in sorted(classes.keys())]


def update_yaml_path():
    """确保 data.yaml 的 path 字段指向当前数据集目录（绝对路径，正斜杠）。
    若 data.yaml 不存在则创建一个最小的；若存在则更新/插入 path 行；
    兼容历史 'qpath' 拼写错误，统一改写为 'path'。"""
    abs_path = paths.dataset.resolve().as_posix()
    if not DATA_YAML.exists():
        DATA_YAML.parent.mkdir(parents=True, exist_ok=True)
        with open(DATA_YAML, "w", encoding="utf-8") as f:
            f.write(f"path: {abs_path}\n\n")
            f.write("train: images/train\n")
            f.write("val: images/val\n\n")
            f.write("names:\n")
        return
    lines = DATA_YAML.read_text(encoding="utf-8").splitlines()
    out = []
    path_written = False
    for line in lines:
        stripped = line.strip()
        # 兼容 qpath/path 拼写
        if re.match(r'^q?path\s*:', stripped):
            if not path_written:
                out.append(f"path: {abs_path}")
                path_written = True
            # 跳过原行（包括 qpath 错误拼写）
            continue
        out.append(line)
    if not path_written:
        # 文件中无 path 字段，在开头插入
        out.insert(0, "")
        out.insert(0, f"path: {abs_path}")
    with open(DATA_YAML, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def write_yaml_classes(class_names):
    """重写 data.yaml 的 names 段（保留其它字段）。"""
    if not DATA_YAML.exists():
        # 新建一个最小的
        with open(DATA_YAML, "w", encoding="utf-8") as f:
            f.write(f"path: {paths.dataset.resolve().as_posix()}\n\n")
            f.write("train: images/train\nval: images/val\n\n")
            f.write("names:\n")
            for i, n in enumerate(class_names):
                f.write(f"  {i}: {n}\n")
        return
    lines = DATA_YAML.read_text(encoding="utf-8").splitlines()
    out = []
    in_names = False
    names_written = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("names:"):
            in_names = True
            out.append("names:")
            for i, n in enumerate(class_names):
                out.append(f"  {i}: {n}")
            names_written = True
            continue
        if in_names:
            if line and not line[0].isspace() and not stripped.startswith("#"):
                in_names = False
                out.append(line)
                continue
            # 跳过旧的 names 条目
            continue
        out.append(line)
    if not names_written:
        out.append("names:")
        for i, n in enumerate(class_names):
            out.append(f"  {i}: {n}")
    with open(DATA_YAML, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def move_split(src_split, name, dst_split):
    """移动图片和对应的标签文件到另一个 split。"""
    src_img = image_path(src_split, name)
    dst_img = image_path(dst_split, name)
    if not src_img.exists():
        return False, "源图片不存在"
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_img), str(dst_img))

    src_lbl = label_path(src_split, name)
    if src_lbl.exists():
        dst_lbl = label_path(dst_split, name)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_lbl), str(dst_lbl))
    return True, "ok"


def delete_image(split, name):
    """删除图片和对应标签。"""
    img = image_path(split, name)
    lbl = label_path(split, name)
    if img.exists():
        img.unlink()
    if lbl.exists():
        lbl.unlink()
    return True


def import_from_url(url, split, name):
    """从网络 URL 下载图片到指定 split。"""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
    except Exception as e:
        return False, f"下载失败: {e}"
    # 如果没给名字，从 URL 推断
    if not name:
        parsed = urllib.parse.urlparse(url)
        name = os.path.basename(parsed.path) or "imported.jpg"
    if not Path(name).suffix:
        name += ".jpg"
    dst = image_path(split, name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)
    return True, name


# ---------- HTTP Handler ----------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # 简化日志
        print("[%s] %s" % (self.command, self.path))

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)
        qs = urllib.parse.parse_qs(parsed.query)

        # 静态文件
        if path == "/" or path == "/index.html":
            return self._serve_static("index.html", "text/html; charset=utf-8")
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            return self._serve_static(rel)

        # API
        if path == "/api/info":
            return self._send_json({
                "classes": parse_yaml_classes(),
                "train": list_images("train"),
                "val": list_images("val"),
                "trainLabeled": labeled_images("train"),
                "valLabeled": labeled_images("val"),
                "datasetRoot": str(paths.dataset),
            })

        if path == "/api/browse":
            # 列出某目录内容，供前端选择数据集根目录 / 模型文件
            target = qs.get("path", [""])[0]
            if not target:
                # 默认列出驱动器根（Windows）或 /
                if os.name == "nt":
                    import string
                    drives = []
                    for letter in string.ascii_uppercase:
                        dp = f"{letter}:\\"
                        if Path(dp).exists():
                            drives.append(dp)
                    return self._send_json({"path": "", "items": drives,
                                            "is_drive_list": True})
                target = "/"
            try:
                p = Path(target).resolve()
            except Exception:
                return self._send_json({"error": "bad path"}, 400)
            if not p.exists():
                return self._send_json({"error": "not found"}, 404)
            if p.is_file():
                return self._send_json({"path": str(p), "is_file": True,
                                        "name": p.name, "ext": p.suffix.lower()})
            items = []
            try:
                for f in p.iterdir():
                    # 跳过隐藏和系统目录
                    name = f.name
                    if name.startswith(".") or name.startswith("$"):
                        continue
                    try:
                        is_dir = f.is_dir()
                    except OSError:
                        continue
                    items.append({
                        "name": name,
                        "path": str(f),
                        "is_dir": is_dir,
                        "is_pt": f.suffix.lower() == ".pt" if not is_dir else False,
                    })
            except PermissionError:
                return self._send_json({"error": "permission denied"}, 403)
            items.sort(key=lambda x: (not x["is_dir"], x["name"].lower()))
            return self._send_json({"path": str(p), "parent": str(p.parent) if str(p.parent) != str(p) else None,
                                    "items": items, "is_drive_list": False})

        if path == "/api/dataset_root":
            return self._send_json({"root": str(paths.dataset)})

        if path == "/api/image":
            split = qs.get("split", ["train"])[0]
            name = qs.get("name", [""])[0]
            p = image_path(split, name)
            if not p.exists():
                return self._send_json({"error": "not found"}, 404)
            ext = p.suffix.lower()
            mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".png": "image/png", ".bmp": "image/bmp",
                    ".webp": "image/webp"}.get(ext, "application/octet-stream")
            with open(p, "rb") as f:
                return self._send_bytes(f.read(), mime)

        if path == "/api/labels":
            split = qs.get("split", ["train"])[0]
            name = qs.get("name", [""])[0]
            return self._send_json({"boxes": read_labels(split, name)})

        if path == "/api/classes":
            return self._send_json({"classes": parse_yaml_classes()})

        self._send_json({"error": "unknown route"}, 404)

    def _serve_static(self, rel, mime=None):
        p = STATIC_DIR / rel
        if not p.exists() or not p.is_file():
            self._send_json({"error": "not found"}, 404)
            return
        if mime is None:
            ext = p.suffix.lower()
            mime = {".html": "text/html; charset=utf-8",
                    ".js": "application/javascript; charset=utf-8",
                    ".css": "text/css; charset=utf-8",
                    ".png": "image/png", ".svg": "image/svg+xml"}.get(ext, "application/octet-stream")
        with open(p, "rb") as f:
            self._send_bytes(f.read(), mime)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)
        try:
            body = self._read_body()
        except Exception:
            return self._send_json({"error": "bad json"}, 400)

        if path == "/api/labels":
            split = body.get("split", "train")
            name = body.get("name", "")
            boxes = body.get("boxes", [])
            write_labels(split, name, boxes)
            return self._send_json({"ok": True})

        if path == "/api/set_dataset":
            root = body.get("root", "")
            if not root:
                return self._send_json({"error": "missing root"}, 400)
            p = Path(root).resolve()
            if not p.exists() or not p.is_dir():
                return self._send_json({"error": "目录不存在"}, 400)
            # 判定是否为空目录（无任何数据集结构）
            has_structure = ((p / "images").exists() or
                              (p / "labels").exists() or
                              (p / "data.yaml").exists())
            if not has_structure:
                # 空目录：创建完整骨架
                (p / "images" / "train").mkdir(parents=True, exist_ok=True)
                (p / "images" / "val").mkdir(parents=True, exist_ok=True)
                (p / "labels" / "train").mkdir(parents=True, exist_ok=True)
                (p / "labels" / "val").mkdir(parents=True, exist_ok=True)
            else:
                # 已有结构：补全缺失的子目录
                for sub in ("images/train", "images/val",
                            "labels/train", "labels/val"):
                    (p / sub).mkdir(parents=True, exist_ok=True)
            set_dataset_root(p)
            update_yaml_path()  # 同步 path 字段到当前绝对路径
            return self._send_json({
                "ok": True,
                "root": str(paths.dataset),
                "classes": parse_yaml_classes(),
                "train": list_images("train"),
                "val": list_images("val"),
                "trainLabeled": labeled_images("train"),
                "valLabeled": labeled_images("val"),
                "datasetRoot": str(paths.dataset),
            })

        if path == "/api/inspect_model":
            model_path = body.get("model_path", "")
            if not model_path or not Path(model_path).is_file():
                return self._send_json({"error": "模型文件不存在"}, 400)
            ok, result = run_auto_annotate(["inspect", "--model", model_path])
            if not ok:
                return self._send_json({"error": result}, 500)
            return self._send_json({"ok": True, "names": result})

        if path == "/api/auto_annotate":
            model_path = body.get("model_path", "")
            split = body.get("split", "train")
            names = body.get("names", [])           # 要预测的图片名（空=全部）
            conf = float(body.get("conf", 0.25))
            iou = float(body.get("iou", 0.45))
            img_size = body.get("imgsz", 640)
            id_mapping = body.get("id_mapping", {})  # {model_cls: dataset_cls}
            if not model_path or not Path(model_path).is_file():
                return self._send_json({"error": "模型文件不存在"}, 400)
            # 收集要预测的图片绝对路径
            if not names:
                names = list_images(split)
            if not names:
                return self._send_json({"error": "该 split 无图片"}, 400)
            img_dir = paths.images_dir / split
            img_paths = [str(img_dir / n) for n in names]
            payload = json.dumps({
                "model": model_path,
                "images": img_paths,
                "conf": conf,
                "iou": iou,
                "imgsz": img_size,
                "id_mapping": id_mapping,
            }, ensure_ascii=False)
            ok, result = run_auto_annotate(["predict", "--payload", payload])
            if not ok:
                return self._send_json({"error": result}, 500)
            # result: {绝对路径: [[cls, cx, cy, w, h, conf], ...]}
            # 转换为 {图片名: [[cls, cx, cy, w, h], ...]}
            out = {}
            for ip, boxes in result.items():
                fn = Path(ip).name
                out[fn] = [[b[0], b[1], b[2], b[3], b[4]] for b in boxes]
            return self._send_json({"ok": True, "results": out,
                                    "confidences": {Path(ip).name: [b[5] for b in boxes] for ip, boxes in result.items()}})

        if path == "/api/classes":
            classes = body.get("classes", [])
            write_yaml_classes(classes)
            return self._send_json({"ok": True, "classes": parse_yaml_classes()})

        if path == "/api/move":
            src = body.get("src")
            dst = body.get("dst")
            name = body.get("name")
            ok, msg = move_split(src, name, dst)
            return self._send_json({"ok": ok, "msg": msg,
                                    "train": list_images("train"),
                                    "val": list_images("val"),
                                    "trainLabeled": labeled_images("train"),
                                    "valLabeled": labeled_images("val")})

        if path == "/api/import":
            url = body.get("url", "")
            split = body.get("split", "train")
            name = body.get("name", "")
            ok, msg = import_from_url(url, split, name)
            return self._send_json({"ok": ok, "msg": msg,
                                    "name": msg if ok and msg != "ok" else name,
                                    "train": list_images("train"),
                                    "val": list_images("val"),
                                    "trainLabeled": labeled_images("train"),
                                    "valLabeled": labeled_images("val")})

        if path == "/api/delete":
            split = body.get("split", "train")
            name = body.get("name", "")
            delete_image(split, name)
            return self._send_json({"ok": True,
                                    "train": list_images("train"),
                                    "val": list_images("val"),
                                    "trainLabeled": labeled_images("train"),
                                    "valLabeled": labeled_images("val")})

        self._send_json({"error": "unknown route"}, 404)

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        path = urllib.parse.unquote(parsed.path)
        if path == "/api/image":
            split = qs.get("split", ["train"])[0]
            name = qs.get("name", [""])[0]
            delete_image(split, name)
            return self._send_json({"ok": True,
                                    "train": list_images("train"),
                                    "val": list_images("val"),
                                    "trainLabeled": labeled_images("train"),
                                    "valLabeled": labeled_images("val")})
        self._send_json({"error": "unknown route"}, 404)


def main():
    os.chdir(str(ROOT))
    # 启动时同步默认数据集 data.yaml 的 path 字段
    try:
        update_yaml_path()
    except Exception as e:
        print(f"警告: 更新 data.yaml path 失败: {e}")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"标注服务已启动: http://localhost:{PORT}/")
    print(f"数据集目录: {DATASET}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n关闭服务")
        server.shutdown()


if __name__ == "__main__":
    main()
