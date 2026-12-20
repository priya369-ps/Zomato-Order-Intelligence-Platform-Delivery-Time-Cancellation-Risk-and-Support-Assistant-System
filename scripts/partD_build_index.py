"""Build or refresh the support policy retrieval artifacts."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parents[1]
runpy.run_path(str(root / "scripts/partD_support_assistant.py"), run_name="__main__")
