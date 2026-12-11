"""Streamlit home page for Bull vs Bear AI Debate."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui import boot, render_footer
from app.views import render_home

render_home(boot("Home"))
render_footer()
