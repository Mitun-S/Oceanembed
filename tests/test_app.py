"""Every page of the app renders without an exception."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = ["overview", "ocean3d", "profile", "maps", "section", "cyclone", "events", "measure",
         "whatif", "validation"]


def _script(root, page):
    import importlib
    import sys

    import streamlit as st
    for p in (root, root + "/src"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from app import data, theme
    theme.apply()
    st.session_state.setdefault("date", data.dates()[4])
    importlib.import_module(f"app.views.{page}").render()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_function(_script, args=(ROOT, page), default_timeout=90).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.title


def test_the_whole_app_starts():
    at = AppTest.from_file(os.path.join(ROOT, "app", "main.py"), default_timeout=90).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.selectbox[0].label == "Date" and len(at.selectbox[0].options) == 12
