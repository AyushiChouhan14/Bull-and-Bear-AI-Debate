"""Dashboard page: ratios, price, drawdown, and anomaly flags."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui import boot, render_footer
from app.views import render_dashboard

render_dashboard(boot("Dashboard"))
render_footer()
