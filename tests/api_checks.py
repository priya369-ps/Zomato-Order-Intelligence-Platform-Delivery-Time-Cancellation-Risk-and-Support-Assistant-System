"""Plain-Python API smoke assertions."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from app import app

assert app is not None
health = app.routes
assert any(route.path == "/health" for route in health)
print("API checks passed")
