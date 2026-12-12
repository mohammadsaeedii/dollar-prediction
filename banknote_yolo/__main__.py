from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

from .dataset import validate_dataset
from .report import summarize


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data/multicurrency/data.yaml"


def _model_class():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -r requirements.txt") from exc
    return YOLO


def _print_dataset(info) -> None:
    print(f"Dataset: {info.root}")
    for split in info.image_counts:
        print(f"{split}: {info.image_counts[split]} images, {info.missing_labels[split]} without label files")
    for class_id, class_name in info.config["names"].items():
        print(f"  {class_id}: {class_name} — {info.box_counts[class_id]} boxes")
    unused = [name for idx, name in info.config["names"].items() if not info.box_counts[idx]]
    if unused:
        print(f"Warning: classes with no boxes: {', '.join(unused)}", file=sys.stderr)


@contextmanager
def _training_config(info):
    with tempfile.TemporaryDirectory(prefix="iran-banknotes-") as directory:
        path = Path(directory) / "data.yaml"
        path.write_text(yaml.safe_dump(info.config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        yield path


def _source(value: str) -> str | int:
    if value.isdecimal():
        return int(value)
    if value.startswith(("http://", "https://", "rtsp://")):
        return value
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise ValueError(f"Source does not exist: {path}")
    return str(path)


def _predict(args) -> None:
    weights = Path(args.weights).expanduser().resolve()
    if not weights.is_file():
        raise ValueError(f"Trained weights not found: {weights}. Run training first.")
    model = _model_class()(str(weights))
    from .reliability import assess
    assessment = assess(weights, model.names)
    if not assessment['ready']:
        raise ValueError("This checkpoint has no qualifying per-class evaluation; denomination output is disabled. Complete training and validation first.")
    import cv2
    import numpy as np
    from .recognition import BanknoteRecognition
    from .reference import outline
    recognizer = BanknoteRecognition(model.names, assessment)

    def annotate(predictor):
        # Run before Ultralytics saves or displays the current image/video frame.
        for result in predictor.results:
            detections, _ = recognizer.recognize(result, args.conf)
            result.banknotes = detections
            result.names = recognizer.class_names
            rows = [[*d["xyxy"], d["confidence"], d["class_id"]] for d in detections]
            result.update(boxes=result.boxes.data.new_tensor(rows).reshape(-1, 6))
            image = result.orig_img.copy()
            for d in detections:
                cv2.polylines(image, [np.int32(outline(d))], True, (160, 235, 95), 2, cv2.LINE_AA)
                x, y = map(int, d["xyxy"][:2])
                label = f"{d['class_name']} {d['confidence']:.2f}"
                origin = (x, max(20, y - 5))
                for color, thickness in [((0, 0, 0), 3), ((160, 235, 95), 1)]:
                    cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .6,
                                color, thickness, cv2.LINE_AA)
            result.orig_img = image

    model.add_callback("on_predict_postprocess_end", annotate)
    source = _source(args.source)
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "detections.jsonl"
    kwargs = dict(source=source, show_boxes=False, conf=args.conf, imgsz=args.imgsz, stream=True,
                  save=True, show=args.show, project=str(output.parent),
                  name=output.name, exist_ok=True, verbose=False)
    if args.device:
        kwargs["device"] = args.device
    frame_number = 0
    try:
        with report_path.open("w", encoding="utf-8") as report:
            for result in model.predict(**kwargs):
                frame_number += 1
                detections = result.banknotes
                row = {"source": result.path, "frame": frame_number,
                       "detections": detections, **summarize(detections)}
                report.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"Frame {frame_number}: {row['counts']} | {row['total_rial']:,} rial")
    except KeyboardInterrupt:
        print("Stopped by user.")
    print(f"Annotated output: {output}")
    print(f"JSONL report: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Iranian rial and US dollar banknote detection with YOLO")
    sub = parser.add_subparsers(dest="command", required=True)
    webcam = sub.add_parser("webcam", help="open the local Persian webcam interface")
    webcam.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "runs/multicurrency_release/weights/best.pt")
    webcam.add_argument("--port", type=int, default=8765)
    webcam.add_argument("--device", default="cpu")
    webcam.add_argument("--no-browser", action="store_true")
    check = sub.add_parser("check-data", help="validate YOLO labels and image splits")
    check.add_argument("--data", type=Path, default=DEFAULT_DATA)

    train = sub.add_parser("train", help="train a denomination detector")
    train.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train.add_argument("--model", default="yolo26n.pt")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--device", help="cpu, mps, or a CUDA device such as 0")
    train.add_argument("--output", type=Path, default=Path("runs/multicurrency"))

    evaluate = sub.add_parser("evaluate", help="measure detection accuracy on the validation split")
    evaluate.add_argument("--data", type=Path, default=DEFAULT_DATA)
    evaluate.add_argument("--weights", required=True)
    evaluate.add_argument("--imgsz", type=int, default=640)
    evaluate.add_argument("--device")
    evaluate.add_argument("--output", type=Path, default=Path("runs/evaluate"))

    predict = sub.add_parser("predict", help="detect notes in an image, video, folder, or webcam")
    predict.add_argument("--weights", required=True)
    predict.add_argument("--source", required=True, help="file/folder/URL or 0 for the webcam")
    predict.add_argument("--conf", type=float, default=0.35)
    predict.add_argument("--imgsz", type=int, default=640)
    predict.add_argument("--device")
    predict.add_argument("--output", type=Path, default=Path("runs/predict"))
    predict.add_argument("--show", action="store_true", help="show a live preview window")

    args = parser.parse_args()
    try:
        if args.command == "webcam":
            from .web import serve
            serve(args.weights, port=args.port, device=args.device, open_browser=not args.no_browser)
        elif args.command == "check-data":
            _print_dataset(validate_dataset(args.data))
        elif args.command == "train":
            if args.epochs < 1 or args.imgsz < 32 or args.batch < 1:
                raise ValueError("epochs, imgsz, and batch must be positive sensible values.")
            info = validate_dataset(args.data)
            _print_dataset(info)
            model = _model_class()(args.model)
            output = args.output.expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            with _training_config(info) as data_path:
                kwargs = dict(data=str(data_path), epochs=args.epochs, imgsz=args.imgsz,
                              batch=args.batch, project=str(output.parent), name=output.name,
                              exist_ok=True)
                if args.device:
                    kwargs["device"] = args.device
                model.train(**kwargs)
            print(f"Best weights: {output / 'weights/best.pt'}")
        elif args.command == "evaluate":
            weights = Path(args.weights).expanduser().resolve()
            if not weights.is_file():
                raise ValueError(f"Trained weights not found: {weights}")
            info = validate_dataset(args.data)
            output = args.output.expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            model = _model_class()(str(weights))
            with _training_config(info) as data_path:
                kwargs = dict(data=str(data_path), imgsz=args.imgsz,
                              project=str(output.parent), name=output.name, exist_ok=True)
                if args.device:
                    kwargs["device"] = args.device
                metrics = model.val(**kwargs)
            print(f"mAP50: {metrics.box.map50:.4f}")
            print(f"mAP50-95: {metrics.box.map:.4f}")
        else:
            if not 0 < args.conf <= 1:
                raise ValueError("conf must be in the range (0, 1].")
            _predict(args)
    except (ValueError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
