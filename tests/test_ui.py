from types import SimpleNamespace

import pytest

from app.ui import cover, css, key_hue, now_playing, queue_row


def test_key_hue_spreads_the_twelve_camelot_numbers_around_the_colour_wheel():
    hues = {key_hue(f"{n}A") for n in range(1, 13)}
    assert len(hues) == 12 and all(0 <= h < 360 for h in hues)
    assert key_hue("8A") == key_hue("8B")  # cùng số: cùng màu, khác độ sáng


def test_cover_colour_follows_the_key_so_major_and_minor_differ_in_lightness():
    assert cover("8A") != cover("8B") and "8A" in cover("8A")


def test_now_playing_and_queue_rows_escape_track_text():
    track = {"track_name": "<b>Hi</b>", "artist_name": "A & B", "bpm": 124.0, "camelot": "8A", "energy": 0.71}
    block = now_playing(track, chosen=2)
    assert "&lt;b&gt;Hi&lt;/b&gt;" in block and "A &amp; B" in block and "124 BPM" in block and "0,71" in block
    row = SimpleNamespace(rank=1, track_name="<i>x</i>", artist_name="y", explanation="cùng tông 8A", bpm=126.0,
                          camelot="8A", energy=0.6, gu_norm=0.9, mix=0.8, final=0.85)
    html_row = queue_row(row)
    assert "&lt;i&gt;x&lt;/i&gt;" in html_row and "cùng tông 8A" in html_row and "0,85" in html_row


@pytest.mark.parametrize("value, width", [(0.5, "50%"), (1.7, "100%"), (-0.2, "0%")])
def test_score_bars_are_clamped_to_the_track(value, width):
    row = SimpleNamespace(rank=1, track_name="t", artist_name="a", explanation="", bpm=120.0, camelot="1B",
                          energy=0.5, gu_norm=value, mix=0.0, final=0.0)
    assert f"width:{width}" in queue_row(row)


def test_css_is_a_style_tag():
    assert css().startswith("<style>") and ".mx-row" in css()
