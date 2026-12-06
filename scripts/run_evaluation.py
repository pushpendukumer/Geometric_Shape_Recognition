"""Run the reproducible evaluation and print a summary.

Usage:
    python scripts/run_evaluation.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_config  # noqa: E402
from gsr.evaluation import run_full_evaluation  # noqa: E402


def main():
    config = get_config()
    config.ensure_directories()
    outcome = run_full_evaluation(config)

    metrics = outcome["metrics"]
    print("=" * 64)
    print("GSR evaluation summary")
    print("=" * 64)
    print(f"Images              : {metrics['total_images']}")
    print(f"Ground-truth shapes : {metrics['total_ground_truth']}")
    print(f"Predictions         : {metrics['total_predictions']}")
    print(f"Matched             : {metrics['matched']}")
    print(f"Classification acc  : {metrics['classification_accuracy']}")
    print(f"Detection precision : {metrics['detection_precision']}")
    print(f"Detection recall    : {metrics['detection_recall']}")
    print(f"Mean time / image   : {metrics['mean_time_ms']} ms")
    print("-" * 64)
    print(f"{'Class':<18} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Sup':>5}")
    for label, v in metrics["per_class"].items():
        if v["support"] == 0:
            continue
        fmt = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        print(f"{label:<18} {fmt(v['precision']):>6} {fmt(v['recall']):>6} "
              f"{fmt(v['f1']):>6} {v['support']:>5}")
    print("-" * 64)
    print("Preprocessing method comparison:")
    for row in outcome["comparison"]:
        acc = "-" if row["accuracy"] is None else f"{row['accuracy']:.3f}"
        recall = "-" if row["detection_recall"] is None else f"{row['detection_recall']:.3f}"
        print(f"  {row['method']:<18} acc={acc:<6} recall={recall:<6}")
    print("-" * 64)
    print(f"Plots and metrics saved to: {config.EVAL_RESULT_DIR}")
    print("  ", ", ".join(outcome["plots"].values()))
    print("[ok] Done.")


if __name__ == "__main__":
    main()