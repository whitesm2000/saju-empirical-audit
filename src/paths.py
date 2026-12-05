import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("SAJU_DATA_DIR", str(REPO / "data"))).expanduser().resolve()
OUT_DIR = Path(os.getenv("SAJU_OUT_DIR", str(REPO / "results"))).expanduser().resolve()


def adb_available(*names):
    if all((DATA_DIR / name).is_file() for name in names):
        return True
    print("Skipping ADB section: licensed input files are absent.")
    return False
