"""Streamlit entry point. Start with ./run.sh."""
from forensics import runtime

runtime.go_offline()

from forensics import registry, ui  # noqa: E402

ui.render(registry.build)
