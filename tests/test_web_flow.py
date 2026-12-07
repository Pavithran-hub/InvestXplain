"""Pytest entry point for the Streamlit end-to-end walkthrough."""

import subprocess
import sys
from pathlib import Path


def test_streamlit_web_flow():
    project_root = Path(__file__).resolve().parents[1]
    script = Path(__file__).with_name("web_flow_runner.py")
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
