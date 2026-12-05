import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# scripts/ and src/{pipeline,deploy,monitoring,ct}/ are not packages; make their modules importable
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "src" / "deploy"))
sys.path.insert(0, str(ROOT / "src" / "monitoring"))
sys.path.insert(0, str(ROOT / "src" / "ct"))
