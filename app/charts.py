"""Hình của app Demo v2 (#28, spec §8 mục 1, 4): vòng Camelot tô sáng các tông mix được, biểu đồ BPM và năng lượng
theo thứ tự bài cho playlist baseline và playlist MixNext."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.player import BASELINE, MIXNEXT
from src.features.camelot import compatible_keys, parse_camelot, same_key

CAMELOT_CODES = tuple(f"{n}{letter}" for letter in "BA" for n in range(1, 13))  # vòng ngoài B (trưởng), vòng trong A (thứ)
CURRENT, COMPATIBLE, OTHER = "current", "compatible", "other"


def camelot_wheel_states(current: str) -> dict[str, str]:
    """Mỗi mã Camelot → "current" (tông đang phát), "compatible" (mix được, cùng định nghĩa với luật #12), "other"."""
    num, letter = parse_camelot(list(CAMELOT_CODES))
    cur_num, cur_letter = parse_camelot([current] * len(CAMELOT_CODES))
    same = same_key(cur_num, cur_letter, num, letter)
    ok = compatible_keys(cur_num, cur_letter, num, letter)
    return {code: CURRENT if s else COMPATIBLE if c else OTHER
            for code, s, c in zip(CAMELOT_CODES, np.asarray(same), np.asarray(ok))}


COLORS = {CURRENT: "#8b5cf6", COMPATIBLE: "#22d3ee", OTHER: "#2a2a36"}  # cùng màu nhấn với app/style.css
PLAYLIST_COLORS = {BASELINE: "#7f7f8f", MIXNEXT: "#8b5cf6"}


def _angle(number: int) -> int:
    """Góc của số Camelot trên vòng, như vòng in sẵn: 12 ở trên cùng, tăng theo chiều kim đồng hồ."""
    return (number % 12) * 30


def camelot_wheel(current: str):
    """Vòng Camelot (Plotly): 12 số quanh vòng, vòng ngoài B (trưởng), vòng trong A (thứ); tô tông đang phát và các tông
    mix được."""
    states = camelot_wheel_states(current)
    fig = go.Figure()
    for letter, base in (("A", 1.0), ("B", 2.0)):  # mỗi vòng một lớp cột, A trong, B ngoài
        codes = [f"{n}{letter}" for n in range(1, 13)]
        fig.add_trace(go.Barpolar(
            r=[1.0] * 12, base=[base] * 12, theta=[_angle(n) for n in range(1, 13)], width=[29] * 12,
            marker_color=[COLORS[states[c]] for c in codes], marker_line_color="#101015", marker_line_width=2,
            text=codes, hovertemplate="%{text}<extra></extra>", showlegend=False,
        ))
        for n, code in zip(range(1, 13), codes):
            fig.add_trace(go.Scatterpolar(r=[base + 0.5], theta=[_angle(n)], mode="text", text=[code],
                                          textfont={"size": 11, "color": "white" if states[code] != COMPATIBLE else "#101015"},
                                          hoverinfo="skip", showlegend=False))
    fig.update_layout(
        polar={"radialaxis": {"visible": False, "range": [0, 3]},
               "angularaxis": {"visible": False, "rotation": 90, "direction": "clockwise"}},
        margin={"l": 10, "r": 10, "t": 10, "b": 10}, height=260, paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def profile_chart(compare):
    """BPM và năng lượng theo thứ tự bài (step) của playlist baseline và MixNext, hai biểu đồ chồng nhau (Plotly)."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("BPM", "Năng lượng"))
    for name, rows in compare.groupby("playlist", sort=False):
        rows = rows.sort_values("step")
        color = PLAYLIST_COLORS.get(name, "#3b6ea5")
        hover = rows["track_name"] + " · " + rows["artist_name"] + " (" + rows["camelot"] + ")"
        for row, column in ((1, "bpm"), (2, "energy")):
            fig.add_trace(go.Scatter(x=rows["step"], y=rows[column], mode="lines+markers", name=name, legendgroup=name,
                                     showlegend=row == 1, line={"color": color}, text=hover,
                                     hovertemplate="bài %{x}: %{y:.2f}<br>%{text}<extra>" + name + "</extra>"),
                          row=row, col=1)
    fig.update_xaxes(title_text="thứ tự bài (0 = đang phát)", dtick=1, row=2, col=1)
    fig.update_layout(height=420, margin={"l": 10, "r": 10, "t": 30, "b": 10}, legend={"orientation": "h", "y": 1.1},
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig
