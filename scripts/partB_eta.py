"""Required Stage 1 entry point."""

from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
shutil.copyfile(root / "models/delivery_model.joblib", root / "models/eta_pipeline.joblib")
print("ETA pipeline: models/eta_pipeline.joblib")
