"""Build the synthetic demo dataset (default: datasets/demo). See helpers/demo_dataset.py."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helpers.demo_dataset import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
