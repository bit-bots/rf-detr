#!/usr/bin/env python3
"""Draw RF-DETR bounding boxes and field-line mask on an image using an exported ONNX model."""

import argparse
from pathlib import Path
import numpy as np
import cv2

MODEL_PATH = "output/inference_model.sim.onnx"
MODEL_FP16 = "output/inference_model.sim.fp16.onnx"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = [
    (230, 25,  75),  (60, 180,  75), (255, 225, 25), (67,  99, 216),
    (245, 130, 48),  (145, 30, 180), (66, 212, 244), (240, 50, 230),
]
LINE_MASK_COLOR = (0, 0, 255)


def load_model(fp16: bool = False):
    import onnxruntime as ort
    model_path = MODEL_FP16 if fp16 else MODEL_PATH
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    output_names = [o.name for o in session.get_outputs()]
    has_line_mask = "line_mask" in output_names
    return session, has_line_mask


def preprocess(image_bgr: np.ndarray, input_h: int, input_w: int) -> np.ndarray:
    img = cv2.resize(image_bgr, (input_w, input_h))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img  = (img - mean) / std
    arr = np.expand_dims(img.transpose(2, 0, 1), 0)  # NCHW
    return arr  # models keep float32 I/O even when internal weights are fp16


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def draw_line_mask(image: np.ndarray, line_mask_logits: np.ndarray, threshold: float, alpha: float) -> np.ndarray:
    img_h, img_w = image.shape[:2]
    probs = sigmoid(line_mask_logits[0, 0])  # [Hd, Wd]
    probs = cv2.resize(probs, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    mask = probs > threshold

    overlay = image.copy()
    overlay[mask] = LINE_MASK_COLOR
    return cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)


def process_image(session, has_line_mask: bool, image_path: Path, threshold: float,
                   line_threshold: float, class_names: list[str], output_dir: Path | None, show: bool):
    _, _, input_h, input_w = session.get_inputs()[0].shape

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Skipping {image_path}: could not read")
        return
    img_h, img_w = image.shape[:2]

    tensor = preprocess(image, input_h, input_w)
    outputs = session.run(None, {"input": tensor})
    output_names = [o.name for o in session.get_outputs()]
    outputs_by_name = dict(zip(output_names, outputs))

    dets = outputs_by_name["dets"]
    logits = outputs_by_name["labels"]

    # dets: [1, 300, 4] normalized (cx, cy, w, h)
    # logits: [1, 300, num_classes]
    boxes  = dets[0]
    probs  = softmax(logits[0])
    class_ids   = probs.argmax(axis=-1)
    confidences = probs.max(axis=-1)

    drawn = image.copy()

    if has_line_mask:
        drawn = draw_line_mask(drawn, outputs_by_name["line_mask"], line_threshold, alpha=0.5)

    count = 0
    for box, cls, conf in zip(boxes, class_ids, confidences):
        if conf < threshold:
            continue

        cx, cy, w, h = box
        x1 = int((cx - w / 2) * img_w)
        y1 = int((cy - h / 2) * img_h)
        x2 = int((cx + w / 2) * img_w)
        y2 = int((cy + h / 2) * img_h)

        color = COLORS[int(cls) % len(COLORS)]
        cv2.rectangle(drawn, (x1, y1), (x2, y2), color, 2)

        label = class_names[cls] if cls < len(class_names) else f"class {cls}"
        text  = f"{label} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(drawn, (x1, y1 - th - baseline - 4), (x1 + tw, y1), color, -1)
        cv2.putText(drawn, text, (x1, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        count += 1

    print(f"{image_path.name}: {count} detections")

    if output_dir:
        out_path = output_dir / image_path.name
        cv2.imwrite(str(out_path), drawn)

    if show:
        cv2.imshow("Detections", drawn)
        key = cv2.waitKey(0)
        cv2.destroyAllWindows()
        if key == ord("q"):
            raise SystemExit(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Image file or directory of images")
    parser.add_argument("-o", "--output", default=None, help="Output file (single image) or directory")
    parser.add_argument("-t", "--threshold", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--line-threshold", type=float, default=0.5, help="Line mask probability threshold")
    parser.add_argument("-c", "--classes", nargs="+", default=[], help="Class names (index order)")
    parser.add_argument("--fp16", action="store_true", help="Use the fp16-exported model")
    parser.add_argument("--model", default=None, help="Override the model path (ignores --fp16 default paths)")
    parser.add_argument("--no-show", action="store_true", help="Don't open a preview window")
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.is_dir():
        images = sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not images:
            raise SystemExit(f"No images found in {input_path}")
    else:
        images = [input_path]

    output_dir = Path(args.output) if args.output else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    if args.model:
        global MODEL_PATH, MODEL_FP16
        MODEL_PATH = MODEL_FP16 = args.model

    session, has_line_mask = load_model(args.fp16)
    for img_path in images:
        process_image(session, has_line_mask, img_path, args.threshold, args.line_threshold,
                       args.classes, output_dir, show=not args.no_show)


if __name__ == "__main__":
    main()
