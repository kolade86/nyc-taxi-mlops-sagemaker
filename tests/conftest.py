import sys
from pathlib import Path

# scripts/ is not a package; make its modules importable in tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
