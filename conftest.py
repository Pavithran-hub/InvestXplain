"""Pytest configuration and root path resolution."""

import sys
from pathlib import Path

# Ensure the root of the project is always on sys.path for test discovery and execution
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

