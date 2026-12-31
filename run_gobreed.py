"""Run the local GoBreed app with its bundled model, templates and SQLite login."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "Backend"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # Prefer the bundled environment when launched from a system interpreter.
    venv = PROJECT / ".venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if sys.prefix == sys.base_prefix and python.is_file():
        return subprocess.call([python, "-B", __file__, *sys.argv[1:]])

    sys.dont_write_bytecode = True
    runtime = ROOT / ".runtime"
    (runtime / "Ultralytics").mkdir(parents=True, exist_ok=True)
    (runtime / "mpl").mkdir(exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(runtime), YOLO_OFFLINE="true",
                      MPLCONFIGDIR=str(runtime / "mpl"))
    import uvicorn
    from Backend.app.app import app

    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    sys.exit(main())
