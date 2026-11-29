"""Ước lượng BPM và tông Camelot từ âm thanh (ticket #34): dùng cho bài mẫu thật, không dùng trong app."""
import pytest

from src.audio.analyze import estimate_bpm, estimate_camelot
from src.audio.synth import SR, synth_clip


@pytest.mark.parametrize("bpm, camelot", [(124.0, "8A"), (95.0, "3B"), (140.0, "11A"), (100.0, "5B"), (82.0, "12A"), (150.0, "1B"), (172.0, "9A")])
def test_bpm_and_key_of_a_clip_with_known_features_are_recovered(bpm, camelot):
    clip = synth_clip(bpm, camelot, 0.6, seconds=15.0)
    assert estimate_bpm(clip, SR) == pytest.approx(bpm, abs=2.0)
    assert estimate_camelot(clip, SR) == camelot
