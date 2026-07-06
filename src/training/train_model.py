"""
Fine-tune a YOLO model on a custom wildlife dataset.

Usage:
  python src/train_model.py --data training/dataset/data.yaml [options]

Options:
  --data PATH       Path to dataset YAML config (required)
  --model PATH      Base model to fine-tune (default: models/yolo11n.pt)
  --epochs N        Number of training epochs (default: 100)
  --batch N         Batch size (default: 16)
  --imgsz N         Training image size in pixels (default: 640)
  --device DEV      Device to train on: 0 for GPU, cpu for CPU (default: 0)
  --project PATH    Output directory for training runs (default: training/runs)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description="Fine-tune YOLO on custom wildlife dataset")
    p.add_argument("--data", required=True, help="Path to dataset data.yaml")
    p.add_argument("--model", default="models/yolo11n.pt", help="Base YOLO model weights")
    p.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100)")
    p.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    p.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    p.add_argument("--device", default="0", help="Device: 0 for GPU, cpu for CPU (default: 0)")
    p.add_argument("--project", default="training/runs", help="Output directory for runs")
    args = p.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: dataset config not found: {data_path}")
        return 1

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: base model not found: {model_path}")
        print("Run the main pipeline once to auto-download yolo11n.pt, or specify a different model.")
        return 1

    from ultralytics import YOLO

    print(f"Loading base model: {model_path}")
    model = YOLO(str(model_path))

    print(f"Starting training:")
    print(f"  Dataset:  {data_path}")
    print(f"  Epochs:   {args.epochs}")
    print(f"  Batch:    {args.batch}")
    print(f"  Img size: {args.imgsz}")
    print(f"  Device:   {args.device}")
    print(f"  Output:   {args.project}")
    print()

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=int(args.device) if args.device.isdigit() else args.device,
        project=args.project,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)

    best_weights = Path(args.project) / "train" / "weights" / "best.pt"
    if best_weights.exists():
        print(f"\nBest weights saved to: {best_weights}")
        print(f"\nTo use this model in the pipeline, update config.yaml:")
        print(f"  paths:")
        print(f"    yolo_model: \"{best_weights}\"")
        print(f"  detection:")
        print(f"    target_classes:")
        print(f"      - 0   # bird")
        print(f"      - 1   # squirrel")
        print(f"      - 2   # deer")
        print(f"      - 3   # turkey")
        print(f"      - 4   # elk")
    else:
        # ultralytics may use a different run name if train/ already exists
        runs_dir = Path(args.project)
        if runs_dir.exists():
            print(f"\nCheck {runs_dir} for the latest training run and best.pt weights.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
