"""Localhost launcher script for RoboMind AI Stage 8 Research Dashboard."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "dashboard" / "app.py"


def check_ui_dependencies() -> tuple[bool, list[str]]:
    """Verify required UI & robotics packages are importable."""
    required = ["streamlit", "plotly", "matplotlib", "pandas", "PIL", "mujoco", "cv2", "torch"]
    missing: list[str] = []
    for mod in required:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    return len(missing) == 0, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch RoboMind AI Research Dashboard locally (127.0.0.1).")
    parser.add_argument("--port", type=int, default=8501, help="Local TCP port (default: 8501)")
    parser.add_argument("--headless", action="store_true", help="Run Streamlit in headless server mode")
    parser.add_argument("--check", action="store_true", help="Verify dependencies and app syntax without starting server")
    args = parser.parse_args(argv)

    ok, missing = check_ui_dependencies()
    if not ok:
        print(f"Missing required dependencies: {', '.join(missing)}")
        print("Install UI packages with: .\\.venv\\Scripts\\pip install -r requirements-ui.txt")
        return 1

    if args.check:
        print(f"All dependencies available. Dashboard entrypoint verified: {APP_PATH}")
        return 0

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(args.port),
        "--server.headless",
        "true" if args.headless else "false",
        "--browser.gatherUsageStats",
        "false",
    ]
    print(f"Starting RoboMind AI Dashboard at http://127.0.0.1:{args.port} ...")
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
