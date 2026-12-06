"""
Quantitative evaluation against manually verified ground truth.

The evaluation compares predicted shape labels with the labels stored in
`data/evaluation/ground_truth.json`. Ground truth is matched to predictions by
nearest centroid, because the pipeline may return a different number of
detections than there are objects.

Metrics produced
    * per-class precision, recall, F1
    * overall classification accuracy
    * a confusion matrix (rows = ground truth, cols = prediction)
    * detection-level precision and recall (with _missed_ handling)
    * processing time statistics
    * a comparison of preprocessing methods

Nothing here invents numbers: a class with no ground-truth examples simply has
undefined recall, which is reported as null.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend - no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .pipeline import ALL_LABELS, run_pipeline  # noqa: E402
from .preprocessing import load_image_from_path  # noqa: E402

MISSED = "_missed_"


def _match_by_centroid(gt_shapes, predictions, distance_threshold):
    """
    Greedy nearest-centroid matching.

    Returns a list of (gt_index, pred_index) pairs.
    """
    pairs = []
    used_gt, used_pred = set(), set()
    # Build all candidate pairs and process the closest first.
    candidates = []
    for gi, gt in enumerate(gt_shapes):
        for pi, pred in enumerate(predictions):
            d = np.hypot(gt["center"][0] - pred["centroid"][0],
                         gt["center"][1] - pred["centroid"][1])
            candidates.append((d, gi, pi))
    candidates.sort(key=lambda t: t[0])

    for d, gi, pi in candidates:
        if gi in used_gt or pi in used_pred:
            continue
        if d <= distance_threshold:
            used_gt.add(gi)
            used_pred.add(pi)
            pairs.append((gi, pi))
    return pairs, used_gt, used_pred


def evaluate_dataset(
    images_dir: Path,
    ground_truth: list,
    params: dict | None = None,
    tolerances: dict | None = None,
) -> dict:
    """Run the pipeline over the dataset and compute all metrics."""
    labels = ALL_LABELS + [MISSED]
    matrix = {a: {b: 0 for b in labels} for a in labels}

    total_gt = 0
    total_pred = 0
    matched = 0
    correct = 0
    times = []
    per_image = []

    for entry in ground_truth:
        image_path = images_dir / entry["image"]
        if not image_path.exists():
            continue
        image = load_image_from_path(str(image_path))
        t0 = time.perf_counter()
        result = run_pipeline(image, params=params, tolerances=tolerances)
        elapsed = (time.perf_counter() - t0) * 1000.0
        times.append(elapsed)

        predictions = result.detections
        gt_shapes = entry["shapes"]
        total_gt += len(gt_shapes)
        total_pred += len(predictions)

        h, w = image.shape[:2]
        threshold = max(30.0, 0.15 * min(h, w))
        pairs, used_gt, used_pred = _match_by_centroid(gt_shapes, predictions, threshold)

        image_correct = 0
        for gi, pi in pairs:
            actual = gt_shapes[gi]["label"]
            predicted = predictions[pi]["label"]
            actual_key = actual if actual in matrix else "Unknown"
            predicted_key = predicted if predicted in matrix else "Unknown"
            matrix[actual_key][predicted_key] += 1
            matched += 1
            if actual_key == predicted_key:
                correct += 1
                image_correct += 1

        # Ground-truth objects that were not matched at all.
        for gi in range(len(gt_shapes)):
            if gi not in used_gt:
                actual = gt_shapes[gi]["label"]
                actual_key = actual if actual in matrix else "Unknown"
                matrix[actual_key][MISSED] += 1

        per_image.append({
            "image": entry["image"],
            "gt": [s["label"] for s in gt_shapes],
            "predicted": [p["label"] for p in predictions],
            "correct": image_correct,
            "time_ms": round(elapsed, 2),
        })

    # --- Derive per-class precision / recall / F1 from the matrix ---------
    per_class = {}
    for label in ALL_LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[a][label] for a in labels if a != label)
        fn = sum(matrix[label][b] for b in labels if b != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = None
        support = sum(matrix[label].values())
        per_class[label] = {
            "precision": None if precision is None else round(precision, 3),
            "recall": None if recall is None else round(recall, 3),
            "f1": None if f1 is None else round(f1, 3),
            "support": support,
        }

    detection_precision = matched / total_pred if total_pred else None
    detection_recall = matched / total_gt if total_gt else None
    classification_accuracy = correct / total_gt if total_gt else None

    return {
        "total_images": len(per_image),
        "total_ground_truth": total_gt,
        "total_predictions": total_pred,
        "matched": matched,
        "classification_accuracy": (
            None if classification_accuracy is None else round(classification_accuracy, 3)
        ),
        "detection_precision": (
            None if detection_precision is None else round(detection_precision, 3)
        ),
        "detection_recall": (
            None if detection_recall is None else round(detection_recall, 3)
        ),
        "mean_time_ms": round(float(np.mean(times)), 2) if times else None,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "confusion_labels": labels,
        "per_image": per_image,
    }


# ---------------------------------------------------------------------------
# Method comparison
# ---------------------------------------------------------------------------
def compare_methods(images_dir: Path, ground_truth: list) -> list:
    """Compare a few preprocessing settings by classification accuracy."""
    variants = [
        ("Otsu", {"threshold_method": "otsu"}),
        ("Adaptive", {"threshold_method": "adaptive"}),
        ("Manual 127", {"threshold_method": "manual", "manual_threshold": 127}),
        ("Otsu + Edge mask", {"threshold_method": "otsu", "use_edge_detection": True}),
    ]
    results = []
    for name, params in variants:
        metrics = evaluate_dataset(images_dir, ground_truth, params=params)
        results.append({
            "method": name,
            "accuracy": metrics["classification_accuracy"],
            "detection_recall": metrics["detection_recall"],
        })
    return results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def save_plots(metrics: dict, comparison: list, output_dir: Path) -> dict:
    """Save confusion-matrix, per-class and method-comparison plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = {}

    labels = [l for l in metrics["confusion_labels"] if l != MISSED]
    labels_plus = labels + [MISSED]
    matrix = np.array([[metrics["confusion_matrix"][a][b] for b in labels_plus]
                       for a in labels_plus])

    # Confusion matrix heatmap.
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels_plus)))
    ax.set_yticks(range(len(labels_plus)))
    ax.set_xticklabels(labels_plus, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels_plus, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title("Confusion Matrix")
    for i in range(len(labels_plus)):
        for j in range(len(labels_plus)):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                        color="black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    plots["confusion_matrix"] = path.name

    # Per-class precision / recall / F1.
    present = [l for l in labels if metrics["per_class"][l]["support"] > 0]
    if present:
        p = [metrics["per_class"][l]["precision"] or 0 for l in present]
        r = [metrics["per_class"][l]["recall"] or 0 for l in present]
        f = [metrics["per_class"][l]["f1"] or 0 for l in present]
        x = np.arange(len(present))
        width = 0.25
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - width, p, width, label="Precision")
        ax.bar(x, r, width, label="Recall")
        ax.bar(x + width, f, width, label="F1")
        ax.set_xticks(x)
        ax.set_xticklabels(present, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Per-class Precision / Recall / F1")
        ax.legend()
        fig.tight_layout()
        path = output_dir / "per_class_metrics.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        plots["per_class_metrics"] = path.name

    # Method comparison.
    if comparison:
        names = [c["method"] for c in comparison]
        acc = [(c["accuracy"] or 0) for c in comparison]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(names, acc, color="#3b6ea5")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Classification accuracy")
        ax.set_title("Preprocessing method comparison")
        plt.xticks(rotation=20, ha="right", fontsize=8)
        fig.tight_layout()
        path = output_dir / "method_comparison.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        plots["method_comparison"] = path.name

    return plots


def run_full_evaluation(config) -> dict:
    """High-level helper used by both the API endpoint and the script."""
    gt_path = config.EVAL_DIR / "ground_truth.json"
    if not gt_path.exists():
        raise FileNotFoundError(
            "ground_truth.json not found. Run 'python scripts/generate_samples.py' first."
        )
    ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))

    metrics = evaluate_dataset(config.EVAL_IMAGE_DIR, ground_truth)
    comparison = compare_methods(config.EVAL_IMAGE_DIR, ground_truth)
    plots = save_plots(metrics, comparison, config.EVAL_RESULT_DIR)

    summary_path = config.EVAL_RESULT_DIR / "metrics.json"
    summary_path.write_text(json.dumps(
        {"metrics": metrics, "comparison": comparison, "plots": plots}, indent=2
    ), encoding="utf-8")

    return {"metrics": metrics, "comparison": comparison, "plots": plots}
