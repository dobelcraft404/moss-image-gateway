"""MOSS Image Gateway — an OpenAI-compatible local image API + simple Gradio UI.

The package is deliberately split into four layers:

* ``config``   — environment-swappable settings and generation profiles
* ``backends`` — pluggable inference engines (MOSS / mock / your own)
* ``jobs``     — a single-flight, bounded queue with progress and retention
* ``server``   — FastAPI HTTP surface (OpenAI Images + task polling + Gradio UI)
"""

import os

# Gradio phones home for a version check at import time unless this is set.
# The gateway is local-only, so opt out before Gradio is ever imported.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

__version__ = "0.1.0"
