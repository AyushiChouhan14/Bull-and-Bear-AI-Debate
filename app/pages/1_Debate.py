"""Debate page: Bull and Bear rounds, the verdict, and evidence chips."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui import boot, render_footer
from app.views import render_debate

render_debate(boot("Debate"))
render_footer()
