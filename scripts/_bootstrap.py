from pathlib import Path
import sys


def bootstrap():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
