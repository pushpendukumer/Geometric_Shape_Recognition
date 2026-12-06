"""Generate demo samples and the evaluation dataset.

Usage:
    python scripts/generate_samples.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_config  # noqa: E402
from gsr import sample_generator  # noqa: E402


def main():
    config = get_config()
    config.ensure_directories()

    meta = sample_generator.write_demo_samples(config.STATIC_SAMPLE_DIR)
    print(f"[ok] Wrote {len(meta)} demo samples to {config.STATIC_SAMPLE_DIR}")

    ground_truth = sample_generator.build_evaluation_dataset(config.EVAL_IMAGE_DIR)
    print(f"[ok] Wrote {len(ground_truth)} evaluation images to {config.EVAL_IMAGE_DIR}")
    print(f"[ok] Ground truth saved to {config.EVAL_DIR / 'ground_truth.json'}")


if __name__ == "__main__":
    main()