"""Giao diện kiểu app nghe nhạc cho MixNext: CSS chung và các khối HTML (bài đang phát, dòng hàng đợi, lịch sử).

Chỉ dựng chuỗi HTML từ dữ liệu bài, không gọi Streamlit, để test được. Danh mục không có ảnh bìa, nên mỗi bài có một
"ảnh bìa" tô màu theo tông Camelot: số Camelot 1–12 → màu quanh vòng màu (cùng cách tô của vòng Camelot in sẵn), vòng
B (trưởng) sáng hơn vòng A (thứ). Hai bài cùng tông có cùng màu, tông kề có màu gần nhau. Mọi chữ lấy từ dữ liệu đều được
escape.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from src.data.schema import TRACK_ID_PATTERN

CSS_FILE = Path(__file__).with_name("style.css")
SPOTIFY_EMBED = "https://open.spotify.com/embed/track/{}"


def spotify_embed_url(track_id: str) -> str | None:
    """URL trình phát nhúng của Spotify cho một bài (track_id là Spotify ID); None nếu không đúng dạng ID.

    Chỉ dựng URL từ ID 22 ký tự chữ và số, vì URL này đi thẳng vào st.iframe.
    """
    return SPOTIFY_EMBED.format(track_id) if re.fullmatch(TRACK_ID_PATTERN, str(track_id)) else None


def css() -> str:
    """Thẻ <style> của app (app/style.css)."""
    return f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>"


def key_hue(camelot: str) -> int:
    """Màu (độ hue 0–359) của tông Camelot: số 1–12 chia đều vòng màu."""
    number = int(str(camelot)[:-1])
    return ((number - 1) * 30) % 360


def cover(camelot: str, size: str = "md") -> str:
    """Ô "ảnh bìa" tô màu theo tông, ghi mã Camelot ở giữa."""
    hue = key_hue(camelot)
    light = 58 if str(camelot).endswith("B") else 42
    style = (f"background:linear-gradient(135deg,hsl({hue},70%,{light}%),hsl({(hue + 40) % 360},65%,{light - 22}%))")
    return f'<div class="mx-cover mx-cover-{size}" style="{style}"><span>{html.escape(str(camelot))}</span></div>'


def _num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def chips(bpm: float, camelot: str, energy: float) -> str:
    """Ba nhãn nhỏ BPM · tông · năng lượng."""
    return ('<div class="mx-chips">'
            f'<span class="mx-chip">{bpm:.0f} BPM</span>'
            f'<span class="mx-chip">{html.escape(str(camelot))}</span>'
            f'<span class="mx-chip">năng lượng {_num(energy)}</span></div>')


def now_playing(track, chosen: int) -> str:
    """Khối "Đang phát": ảnh bìa lớn, tên bài, nghệ sĩ, nhãn đặc trưng, số bài đã chọn trong phiên."""
    return (
        '<div class="mx-hero">'
        f'{cover(track["camelot"], "lg")}'
        '<div class="mx-hero-text">'
        '<div class="mx-eyebrow">Đang phát</div>'
        f'<div class="mx-hero-title">{html.escape(str(track["track_name"]))}</div>'
        f'<div class="mx-hero-artist">{html.escape(str(track["artist_name"]))}</div>'
        f'{chips(track["bpm"], track["camelot"], track["energy"])}'
        f'<div class="mx-muted">Đã chọn {chosen} bài trong phiên này</div>'
        '</div></div>'
    )


def _bar(label: str, value: float) -> str:
    width = max(0.0, min(1.0, float(value))) * 100
    return (f'<div class="mx-bar"><span class="mx-bar-label">{label}</span>'
            f'<span class="mx-bar-track"><span class="mx-bar-fill" style="width:{width:.0f}%"></span></span>'
            f'<span class="mx-bar-value">{_num(value)}</span></div>')


def queue_row(row) -> str:
    """Một bài trong hàng đợi: hạng, ảnh bìa nhỏ, tên bài và nghệ sĩ, nhãn đặc trưng, dòng giải thích, ba thanh điểm
    (gu đã chuẩn hóa, mix, điểm cuối)."""
    return (
        '<div class="mx-row">'
        f'<div class="mx-rank">{int(row.rank)}</div>'
        f'{cover(row.camelot, "sm")}'
        '<div class="mx-row-main">'
        f'<div class="mx-row-title">{html.escape(str(row.track_name))}</div>'
        f'<div class="mx-row-artist">{html.escape(str(row.artist_name))}</div>'
        f'<div class="mx-row-why">{html.escape(str(row.explanation))}</div>'
        '</div>'
        f'{chips(row.bpm, row.camelot, row.energy)}'
        f'<div class="mx-scores">{_bar("gu", row.gu_norm)}{_bar("mix", row.mix)}{_bar("cuối", row.final)}</div>'
        '</div>'
    )


def section(title: str, note: str = "") -> str:
    """Tiêu đề mục kèm dòng chú thích nhỏ."""
    sub = f'<div class="mx-muted">{html.escape(note)}</div>' if note else ""
    return f'<div class="mx-section"><div class="mx-section-title">{html.escape(title)}</div>{sub}</div>'
