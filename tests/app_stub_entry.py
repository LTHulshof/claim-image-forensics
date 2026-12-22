"""AppTest entry: the real UI with stub detectors (tests only, not reachable from app.py)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forensics import ui  # noqa: E402
from forensics.registry import Loaded  # noqa: E402
import stubs  # noqa: E402


class Unavailable:
    available = False
    unavailable_reason = "Model usage permission is not confirmed (stub)"


def stub_factory(key, settings):
    if os.environ.get("STUB_MODE") == "unavailable":
        return Loaded(Unavailable())
    detector = stubs.probe_stub(device=settings.device) if key == "probe" else stubs.dinolizer_stub(device=settings.device)
    return Loaded(stubs.Counting(detector))


ui.render(stub_factory)
