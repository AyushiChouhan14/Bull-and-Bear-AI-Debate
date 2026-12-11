"""One logging setup for the app and the command-line tools."""

from __future__ import annotations

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Send logs to stderr if nothing else has configured logging yet.

    A host that already attached a handler, such as Streamlit, keeps that
    handler. The root level is still lowered so info logs are not dropped.
    """
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        return
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)
