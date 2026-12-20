"""Required Stage 2 entry point."""

import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
shutil.copyfile(root / "models/cancellation_model.joblib", root / "models/cancel_pipeline.joblib")
(root / "models/cancel_threshold.json").write_text(
    json.dumps({"threshold": 0.5, "selection_method": "default 0.5; rerun cost analysis in partB_model_pipeline.py"}, indent=2),
    encoding="utf-8",
)
print("Cancellation pipeline: models/cancel_pipeline.joblib threshold=0.5")
