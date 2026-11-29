import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# scripts/, src/pipeline/ and src/deploy/ are not packages; make their modules importable
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "src" / "deploy"))
