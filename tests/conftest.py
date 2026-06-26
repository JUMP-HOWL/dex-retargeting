import sys
from pathlib import Path

# Ensure the repo's own src/ shadows any installed dex_retargeting in site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
