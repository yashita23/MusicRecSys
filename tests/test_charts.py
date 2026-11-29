"""Hình của app Demo v2 (#28): vòng Camelot, biểu đồ BPM và năng lượng theo thứ tự bài."""
import pytest

from app.charts import CAMELOT_CODES, camelot_wheel_states


def test_the_wheel_has_the_24_camelot_codes():
    assert len(CAMELOT_CODES) == 24 and len(set(CAMELOT_CODES)) == 24
    assert {"1A", "12A", "1B", "12B"} <= set(CAMELOT_CODES)


@pytest.mark.parametrize("current, mixable", [
    ("8A", {"7A", "9A", "8B"}),
    ("12B", {"11B", "1B", "12A"}),  # vòng: 12 và 1 liền nhau
    ("1A", {"12A", "2A", "1B"}),
])
def test_wheel_marks_the_playing_key_and_the_keys_it_mixes_into(current, mixable):
    states = camelot_wheel_states(current)
    assert set(states) == set(CAMELOT_CODES)
    assert {code for code, s in states.items() if s == "current"} == {current}
    assert {code for code, s in states.items() if s == "compatible"} == mixable  # bước chéo (8A→9B) không tính
    assert sum(s == "other" for s in states.values()) == 20


def test_figures_build_from_a_key_and_a_comparison_table():
    import pandas as pd

    from app.charts import camelot_wheel, profile_chart

    wheel = camelot_wheel("8A")
    assert len(wheel.data) == 2 + 24  # hai vòng tô màu, 24 nhãn
    compare = pd.DataFrame({"playlist": ["baseline"] * 3 + ["MixNext"] * 3, "step": [0, 1, 2] * 2,
                            "bpm": [120, 130, 90, 120, 122, 124], "energy": [0.5, 0.7, 0.2, 0.5, 0.52, 0.55],
                            "track_name": list("abcdef"), "artist_name": list("uvwxyz"), "camelot": ["8A"] * 6})
    chart = profile_chart(compare)
    assert {t.name for t in chart.data} == {"baseline", "MixNext"} and len(chart.data) == 4
