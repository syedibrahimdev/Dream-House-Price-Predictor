"""Streamlit app tests."""
from streamlit.testing.v1 import AppTest

APP = "../app.py"


def _number(at: AppTest, label: str):
    return next(n for n in at.number_input if n.label.startswith(label))


def _predict(at: AppTest) -> AppTest:
    return at.button[0].click().run(timeout=60)


def test_default_prediction_and_explanation_render() -> None:
    at = _predict(AppTest.from_file(APP).run(timeout=60))
    assert not at.exception
    assert at.success and "Estimated Value" in at.success[0].value
    assert not at.warning  # explanation no longer crashes into a warning


def test_one_story_with_second_floor_is_rejected() -> None:
    at = AppTest.from_file(APP).run(timeout=60)
    _number(at, "2nd Floor Area").set_value(800)
    at = _predict(at)
    assert any("2nd floor" in w.value for w in at.warning)
    assert not at.success


def test_year_sold_limited_to_data_range() -> None:
    at = AppTest.from_file(APP).run(timeout=60)
    year_sold = _number(at, "Year Sold")
    assert (year_sold.min, year_sold.max) == (2006, 2010)


def test_second_floor_increases_estimate() -> None:
    at = _predict(AppTest.from_file(APP).run(timeout=60))
    base = at.success[0].value
    at = AppTest.from_file(APP).run(timeout=60)
    next(s for s in at.selectbox if s.label == "House Style").set_value("2Story")
    _number(at, "2nd Floor Area").set_value(900)
    at = _predict(at)
    parse = lambda v: float(v.split("$")[1].split("*")[0].replace(",", ""))
    assert parse(at.success[0].value) > parse(base)
