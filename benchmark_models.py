"""Comparable validation benchmark for the IndicDLP YOLOv10x and DocLayout-YOLO checkpoints.

Example:
    python benchmark_models.py --data path/to/indic.yaml --device 0

This evaluates the individual detectors on one validation split. It does not benchmark
the app's multi-scale or Weighted Boxes Fusion stages.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = {
    "YOLOv10x": ROOT / "weights" / "md2_PT_indicdlp_FT.pt",
    "DocLayout-YOLO": ROOT / "weights" / "doclayout_yolo_indicdlp.pt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Ultralytics-compatible dataset YAML")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark_results")
    parser.add_argument("--split", choices=("val", "test"), default="test",
                        help="Use a held-out test split for final presentation results when available")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="For example: 0, 0,1, or cpu; defaults to available CUDA")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--weights-yolov10x", type=Path, default=DEFAULT_WEIGHTS["YOLOv10x"])
    parser.add_argument("--weights-doclayout", type=Path, default=DEFAULT_WEIGHTS["DocLayout-YOLO"])
    return parser.parse_args()


def metrics_for(model, args: argparse.Namespace) -> dict:
    results = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=0.001,
        iou=0.7,
        plots=False,
        verbose=False,
    )
    box = results.box
    speed = getattr(results, "speed", {}) or {}
    inference_ms = float(speed.get("inference", 0.0) or 0.0)
    names = getattr(results, "names", None) or getattr(model, "names", {}) or {}
    per_class = []
    maps = getattr(box, "maps", None)
    if maps is not None:
        for class_id, ap in enumerate(maps):
            class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
            per_class.append({"class_id": class_id, "class_name": class_name, "map50_95": float(ap)})
    return {
        "map50_95": float(box.map),
        "map50": float(box.map50),
        "map75": float(box.map75),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "preprocess_ms_per_image": float(speed.get("preprocess", 0.0) or 0.0),
        "inference_ms_per_image": inference_ms,
        "postprocess_ms_per_image": float(speed.get("postprocess", 0.0) or 0.0),
        "inference_images_per_second": 1000.0 / inference_ms if inference_ms > 0 else None,
        "per_class": per_class,
    }


def write_comparison_plot(rows: list[dict], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    names = [row["model"] for row in rows]
    colors = ["#2878B5", "#F28E2B"][:len(rows)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    accuracies = [row["map50_95"] * 100 for row in rows]
    axes[0].bar(names, accuracies, color=colors)
    axes[0].set_title("Validation accuracy")
    axes[0].set_ylabel("mAP@[0.50:0.95] (%)")
    axes[0].set_ylim(0, max(100, max(accuracies, default=0) * 1.15))
    for i, value in enumerate(accuracies):
        axes[0].text(i, value + 1, f"{value:.1f}%", ha="center", fontweight="bold")

    latency = [row["inference_ms_per_image"] for row in rows]
    axes[1].bar(names, latency, color=colors)
    axes[1].set_title("Inference latency")
    axes[1].set_ylabel("Milliseconds per image (lower is better)")
    axes[1].set_ylim(0, max(latency, default=0) * 1.2 or 1)
    for i, value in enumerate(latency):
        axes[1].text(i, value + max(latency, default=0) * 0.03, f"{value:.1f} ms", ha="center", fontweight="bold")

    fig.suptitle("IndicDLP checkpoint benchmark")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Dataset YAML not found: {args.data}\nPass --data with a valid dataset YAML path.")
    for name, path in (("YOLOv10x", args.weights_yolov10x), ("DocLayout-YOLO", args.weights_doclayout)):
        if not path.is_file():
            raise SystemExit(f"{name} checkpoint not found: {path}")

    import torch
    from ultralytics import YOLO
    from doclayout_yolo import YOLOv10

    if args.device is None:
        args.device = "0" if torch.cuda.is_available() else "cpu"
    args.output.mkdir(parents=True, exist_ok=True)

    models = [
        ("YOLOv10x", args.weights_yolov10x, YOLO),
        ("DocLayout-YOLO", args.weights_doclayout, YOLOv10),
    ]
    summary_rows = []
    class_rows = []
    for name, checkpoint, loader in models:
        print(f"[{name}] loading {checkpoint}", flush=True)
        model = loader(str(checkpoint))
        result = metrics_for(model, args)
        summary_rows.append({
            "model": name,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_mb": round(checkpoint.stat().st_size / 1_000_000, 3),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            **{key: value for key, value in result.items() if key != "per_class"},
        })
        for row in result["per_class"]:
            class_rows.append({"model": name, **row})
        print(
            f"[{name}] mAP50-95={result['map50_95']:.4f}, "
            f"mAP50={result['map50']:.4f}, P={result['precision']:.4f}, "
            f"R={result['recall']:.4f}, inference={result['inference_ms_per_image']:.2f} ms/image",
            flush=True,
        )

    summary_path = args.output / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    classes_path = args.output / "per_class_ap.csv"
    if class_rows:
        with classes_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(class_rows[0]))
            writer.writeheader()
            writer.writerows(class_rows)
    write_comparison_plot(summary_rows, args.output / "comparison.png")

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "dataset_yaml": str(args.data.resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "note": "Single-scale individual-model validation; no app-level pruning, multi-scale fusion, or model ensemble.",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved benchmark files to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
