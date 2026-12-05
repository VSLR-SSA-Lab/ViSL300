"""Makes the packages prepared by third_party/setup.sh importable."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "third_party"
if not (ROOT / "i3d" / "__init__.py").exists():
    raise ImportError("the third-party model code was not found; please run `bash third_party/setup.sh` in the benchmarks folder first (see the Setup section of benchmarks/README.md)")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
