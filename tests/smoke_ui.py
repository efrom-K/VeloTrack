"""Portable offline entry-point smoke; run as a script from the repository root."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "frontend"))
app = AppTest.from_file(str(root / "frontend/app.py"), default_timeout=45).run()
assert not app.exception
assert app.title[0].value == "VeloTrack"
assert app.selectbox[0].value == "coco"
app.selectbox[0].set_value("grid").run()
assert not app.exception
assert app.selectbox[0].value == "grid"
print("Streamlit launch and detector selection OK")
