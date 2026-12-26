"""The root-cause page renders with no API key. Skipped where the app extras are absent."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest

PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "1_Root_Causes.py"


def test_root_cause_page_renders(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception
    assert len(at.metric) == 3
    at.radio[0].set_value("Tickets").run()
    assert not at.exception


def test_deflection_sliders_update_the_numbers():
    at = AppTest.from_file(str(PAGE.with_name("2_Deflection.py")), default_timeout=60).run()
    assert not at.exception
    assert "Default scenario" in at.info[0].value
    before = at.metric[1].value
    at.slider[0].set_value(60).run()
    assert at.metric[1].value != before
    assert "Your scenario" in at.info[0].value


def test_triage_page_answers_a_ticket():
    at = AppTest.from_file(str(PAGE.with_name("3_Triage.py")), default_timeout=120).run()
    assert not at.exception
    at.text_input[0].set_value("All my documents have disappeared")
    at.button[0].click().run()
    assert not at.exception
    assert at.success or at.warning


def test_evaluation_page_renders():
    at = AppTest.from_file(str(PAGE.with_name("4_Evaluation.py")), default_timeout=60).run()
    assert not at.exception
    assert len(at.table) == 3
