"""App MixNext, Demo v2 (#21, #28, spec §8 mục 1–5).

Thanh bên: chọn đầu vào (một playlist test, hoặc tự chọn 3 bài tìm theo tên để thử cold-start), loại điểm mix (theo luật
hoặc học), thanh trượt α, quay lại, bắt đầu lại.
Tab "Nghe": bài đang phát kèm vòng Camelot tô sáng các tông mix được; nghe thử chuyển bài (#34): crossfade bài đang phát
sang một bài trong hàng đợi bằng âm thanh tổng hợp, và cặp bài mẫu thật (Free Music Archive); hàng đợi top-10 kèm giải
thích; lịch sử phiên.
Tab "So sánh": playlist baseline (chỉ theo gu, α = 1) cạnh playlist MixNext (α và điểm mix đang chọn), cùng nối tiếp
phiên hiện tại, kèm biểu đồ BPM và năng lượng theo thứ tự bài.

    streamlit run app/main.py      # ở thư mục gốc repo, để Streamlit đọc .streamlit/config.toml (chạy offline)

Đọc artifacts/ (#20) theo app/config.toml; muốn dùng file config khác thì đặt biến môi trường MIXNEXT_CONFIG.
App chỉ gợi ý: không tự phát và không tự chuyển bài. Mọi logic nằm trong app/player.py và app/charts.py; file này chỉ
hiển thị.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` chỉ thêm app/ vào sys.path; cần gốc repo để import app và src
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.charts import camelot_wheel, profile_chart  # noqa: E402
from app.config import DEFAULT_CONFIG, AppConfig, load_config  # noqa: E402
from app.player import (  # noqa: E402
    BASELINE, CHAIN_LENGTH, MIX_LABELS, MIXNEXT, N_CUSTOM_SEED, PLAYLIST_LABELS, Player, SampleDeck,
)
from src.audio.crossfade import HEAD_SECONDS, OVERLAP_SECONDS, TAIL_SECONDS  # noqa: E402
from src.audio.clips import ENERGY_NOTE, index_mtime  # noqa: E402

BUILD_COMMANDS = (
    "python -m src.export_artifacts --input <thư mục Kaggle đã tải> --out artifacts   # bản thật (#20)\n"
    "python -m src.export_artifacts --fake --out artifacts                          # dữ liệu giả để thử"
)
# (nhãn, độ rộng) của các cột hàng đợi
QUEUE_COLUMNS = (("#", 0.4), ("Bài", 3.2), ("BPM", 0.8), ("Camelot", 0.8), ("Năng lượng", 0.9), ("Điểm gu", 0.8),
                 ("Điểm mix", 0.8), ("Điểm cuối", 0.8), ("Giải thích", 4.0), ("", 0.8))
WIDTHS = [width for _, width in QUEUE_COLUMNS]
SOURCE_PLAYLIST, SOURCE_CUSTOM = "playlist", "custom"
SOURCE_LABELS = {SOURCE_PLAYLIST: "Playlist test", SOURCE_CUSTOM: f"Tự chọn {N_CUSTOM_SEED} bài"}
CHAIN_COLUMNS = ["playlist", "step", "track_name", "artist_name", "bpm", "camelot", "energy", "explanation"]
CHAIN_CONFIG = {
    "playlist": None, "step": "#", "track_name": "Bài", "artist_name": "Nghệ sĩ", "camelot": "Camelot",
    "bpm": st.column_config.NumberColumn("BPM", format="%.0f"),
    "energy": st.column_config.NumberColumn("Năng lượng", format="%.2f"), "explanation": "Chuyển từ bài trước",
}


def decimal(x: float) -> str:
    """Số 2 chữ số thập phân với dấu phẩy, như dòng giải thích."""
    return f"{x:.2f}".replace(".", ",")


@st.cache_resource(max_entries=1)
def load_player(cfg: AppConfig, modified: tuple[int, ...]) -> Player:
    """Đọc lại khi file artifacts đổi (modified: thời điểm sửa của từng file), không cần khởi động lại app."""
    del modified  # chỉ để làm khóa cache; không đặt tên _modified vì Streamlit bỏ tham số có dấu _ khỏi khóa
    return Player.from_dir(cfg.artifacts)


@st.cache_resource(max_entries=1)
def load_deck(folder: Path | None, modified: int, _weights) -> SampleDeck:
    """Bài mẫu thật (#34); đọc lại khi samples.json đổi (modified)."""
    del modified
    return SampleDeck.from_dir(folder, _weights)


@st.cache_data(max_entries=64)
def transition_preview(_player: Player, current_id: str, next_id: str, modified: tuple[int, ...]) -> bytes:
    """WAV nghe thử chuyển bài tổng hợp; nhớ theo cặp bài (và artifacts)."""
    del modified
    return _player.transition_audio(current_id, next_id)


@st.cache_data(max_entries=32)
def compare(_player: Player, tracks: tuple[str, ...], alpha: float, mix: str, modified: tuple[int, ...]) -> pd.DataFrame:
    """Hai playlist của tab So sánh; nhớ theo bộ bài, α, loại mix (và artifacts) để chọn bài ở tab Nghe không tính lại."""
    del modified
    return _player.compare_tracks(tracks, alpha, mix=mix)


def stop_with_error(message: str) -> None:
    st.error(message)
    st.stop()


st.set_page_config(page_title="MixNext", layout="wide")
st.title("MixNext")
st.caption("Gợi ý bài tiếp theo vừa hợp gu vừa chuyển bài mượt. Bạn chọn bài tiếp theo trong hàng đợi; app không tự phát.")

config_path = Path(os.environ.get("MIXNEXT_CONFIG", DEFAULT_CONFIG))
try:
    cfg = load_config(config_path)
except (OSError, ValueError) as err:  # không có file config, TOML sai (TOMLDecodeError là ValueError), thiếu khóa
    stop_with_error(f"Không đọc được file config `{config_path}`: {err}")
missing = cfg.missing_files()
if missing:
    stop_with_error(
        f"Thiếu file trong `{cfg.artifacts}`: " + ", ".join(f"`{p.name}`" for p in missing)
        + f".\n\nTạo artifacts/ (chạy ở thư mục gốc repo):\n```\n{BUILD_COMMANDS}\n```\nhoặc sửa đường dẫn trong `{config_path}`."
    )
modified = tuple(p.stat().st_mtime_ns for p in cfg.files)
try:
    player = load_player(cfg, modified)
except ValueError as err:  # artifacts sai định dạng (load_artifacts kiểm tra)
    stop_with_error(f"artifacts/ không đúng định dạng: {err}")

deck = load_deck(cfg.audio_samples, index_mtime(cfg.audio_samples), player.rule_weights)


def reset_alpha() -> None:
    """Đổi loại điểm mix thì α về giá trị của loại đó trong mix_params.json (#25 chọn)."""
    st.session_state["alpha"] = player.default_alpha_for(st.session_state["mix"])


def track_label(track_id: str) -> str:
    row = player.track(track_id)
    return f"{row['track_name']} · {row['artist_name']}"


with st.sidebar:
    source = st.radio("Đầu vào", list(SOURCE_LABELS), format_func=SOURCE_LABELS.get, key="source", horizontal=True)
    current = st.session_state.get("session")
    if source == SOURCE_PLAYLIST:
        playlist = st.selectbox("Playlist (phiên test)", player.playlists, format_func=lambda s: f"Playlist {s}", key="playlist")
        st.session_state["session"] = player.session_for_playlist(current, playlist)
    else:
        query = st.text_input("Tìm bài theo tên bài hoặc nghệ sĩ (không cần dấu)", key="search")
        # picked_ids: id các bài đã chọn ở lần chạy trước (giá trị của ô chọn trong session_state có thể là nhãn hiển thị)
        options = player.search_options(query, st.session_state.get("picked_ids", []))
        picked = st.multiselect(f"Chọn đúng {N_CUSTOM_SEED} bài (bài cuối là bài đang phát)", options,
                                format_func=track_label, max_selections=N_CUSTOM_SEED, key="picked")
        st.session_state["picked_ids"] = list(picked)
        if st.button(f"Bắt đầu với {N_CUSTOM_SEED} bài này", key="start_custom", disabled=len(picked) != N_CUSTOM_SEED,
                     width="stretch"):
            st.session_state["session"] = player.start_custom(picked)
        else:
            custom = player.custom_session(current)
            if custom is None:
                st.session_state.pop("session", None)  # vừa chuyển từ playlist test sang, hoặc artifacts đổi
    if st.session_state.get("mix") != player.resolve_mix(st.session_state.get("mix")):  # lần đầu, hoặc hết mix học
        st.session_state["mix"] = player.resolve_mix(None)
        st.session_state["alpha"] = player.default_alpha_for(st.session_state["mix"])
    mix = st.radio("Điểm mix", player.mix_kinds, format_func=MIX_LABELS.get, key="mix", on_change=reset_alpha,
                   help="Mix theo luật: lệch BPM, vòng Camelot, chênh năng lượng. Mix học: học từ các cặp bài liền nhau trong playlist thật.")
    alpha = st.slider("α", 0.0, 1.0, step=0.05, key="alpha", help="α = 1: chỉ theo điểm gu. α = 0: chỉ theo điểm mix.")
    note = "" if player.has_own_alpha(mix) else "; mix học chưa có α riêng, dùng α của luật"
    st.caption(f"← mix mượt · đúng gu → (α trong mix_params.json: {decimal(player.default_alpha_for(mix))}{note})")
    if "session" in st.session_state:
        back, restart = st.columns(2)
        if back.button("Quay lại", key="back", width="stretch"):
            st.session_state["session"] = player.back(st.session_state["session"])
        if restart.button("Bắt đầu lại", key="restart", width="stretch"):
            st.session_state["session"] = player.restart(st.session_state["session"])
    st.caption(f"Mô hình gu: {player.model} · {MIX_LABELS[mix].lower()}")

if "session" not in st.session_state:
    st.info(f"Tìm và chọn đúng {N_CUSTOM_SEED} bài ở thanh bên, rồi bấm \"Bắt đầu\" để nhận gợi ý cho một phiên mới (cold-start).")
    st.stop()

session = st.session_state["session"]
queue = player.queue(session, alpha, mix=mix)
for track_id in queue["track_id"]:  # nút chọn xử lý trước khi vẽ, để bài đang phát và hàng đợi cập nhật ngay
    if st.session_state.get(f"choose_{track_id}"):
        session = st.session_state["session"] = player.choose(session, track_id, alpha, mix=mix)
        queue = player.queue(session, alpha, mix=mix)
        break

listen, comparison = st.tabs(["Nghe", "So sánh"])

with listen:
    playing = player.now_playing(session)
    info, wheel = st.columns([3, 1])
    with info:
        st.subheader("Bài đang phát")
        st.markdown(f"**{playing['track_name']}** · {playing['artist_name']}")
        bpm, camelot, energy, step = st.columns(4)
        bpm.metric("BPM", f"{playing['bpm']:.0f}")
        camelot.metric("Camelot", playing["camelot"])
        energy.metric("Năng lượng", decimal(playing["energy"]))
        step.metric("Bài đã chọn", len(session.chosen))
    with wheel:
        st.plotly_chart(camelot_wheel(playing["camelot"]), width="stretch", config={"displayModeBar": False},
                        key="wheel")
        st.caption("Đỏ: tông đang phát · vàng: tông mix được")

    with st.container(border=True):
        st.markdown("**Nghe thử chuyển bài**")
        listen_to = st.selectbox("Chuyển sang bài trong hàng đợi", queue["track_id"].tolist(), key="preview_next",
                                 format_func=lambda t: f"{player.track(t)['track_name']} · {player.track(t)['artist_name']}")
        st.audio(transition_preview(player, session.current, listen_to, modified), format="audio/wav")
        st.caption(f"Âm thanh tổng hợp từ BPM, tông và năng lượng của hai bài (dữ liệu không có file nhạc): "
                   f"{TAIL_SECONDS:.0f} giây cuối bài đang phát nối sang {HEAD_SECONDS:.0f} giây đầu bài kế, "
                   f"chồng {OVERLAP_SECONDS:.0f} giây. App không tự phát: bấm nút phát để nghe.")
        if len(deck.ids) >= 2:
            st.markdown("**Bài mẫu thật (Free Music Archive)**")
            best_a, best_b = deck.best_pair()  # mở sẵn cặp mix tốt nhất; đổi sang cặp khác để nghe khác biệt
            left, right = st.columns(2)
            first = left.selectbox("Bài đang phát", deck.ids, index=deck.ids.index(best_a), format_func=deck.label,
                                   key="sample_a")
            second = right.selectbox("Bài kế", deck.ids, index=deck.ids.index(best_b), format_func=deck.label,
                                     key="sample_b")
            wav, score, explanation = deck.pair(first, second)
            st.audio(wav, format="audio/wav")
            st.caption(f"Điểm mix theo luật {decimal(score)} · {explanation}. BPM và tông của bài mẫu là ước lượng từ "
                       f"audio; {ENERGY_NOTE}.")
            st.caption("Nguồn: Free Music Archive. " + " · ".join(deck.credit(t) for t in dict.fromkeys([first, second]))
                       + ". Đoạn nghe là bản đã cắt và crossfade, giữ giấy phép của bài gốc.")

    st.subheader("Hàng đợi gợi ý")
    for col, (label, _) in zip(st.columns(WIDTHS), QUEUE_COLUMNS):
        col.markdown(f"**{label}**")
    for row in queue.itertuples():
        cols = st.columns(WIDTHS)
        cols[0].write(row.rank)
        cols[1].write(f"{row.track_name} · {row.artist_name}")
        cols[2].write(f"{row.bpm:.0f}")
        cols[3].write(row.camelot)
        cols[4].write(decimal(row.energy))
        cols[5].write(decimal(row.gu_norm))
        cols[6].write(decimal(row.mix))
        cols[7].write(decimal(row.final))
        cols[8].write(row.explanation)
        cols[9].button("Chọn", key=f"choose_{row.track_id}")

    st.subheader("Lịch sử phiên")
    history = player.history(session)
    st.dataframe(
        history[["step", "source", "track_id", "track_name", "artist_name", "bpm", "camelot", "energy", "explanation"]],
        hide_index=True,
        column_config={
            "step": "Bước", "source": "Nguồn", "track_id": None, "track_name": "Bài", "artist_name": "Nghệ sĩ",
            "bpm": st.column_config.NumberColumn("BPM", format="%.0f"), "camelot": "Camelot",
            "energy": st.column_config.NumberColumn("Năng lượng", format="%.2f"), "explanation": "Chuyển từ bài trước",
        },
    )

with comparison:
    st.caption(f"Cùng nối tiếp phiên hiện tại {CHAIN_LENGTH} bài: baseline chỉ theo gu (α = 1), MixNext theo "
               f"α = {decimal(alpha)} và {MIX_LABELS[mix].lower()}. Bài 0 là bài đang phát.")
    table = compare(player, session.tracks, alpha, mix, modified)
    smooth = player.compare_smoothness(table)
    for col, name in zip(st.columns(2), (BASELINE, MIXNEXT)):
        with col:
            st.subheader(PLAYLIST_LABELS[name])
            m = smooth[name]
            a, b, c = st.columns(3)
            a.metric("Tỉ lệ cặp mix được", f"{m.mixable_pct:.0f}%")
            b.metric("Tông tương thích", f"{m.key_compatible_pct:.0f}%")
            c.metric("Lệch BPM TB", f"{m.bpm_delta_pct:.1f}%")
            st.dataframe(table.loc[table["playlist"] == name, CHAIN_COLUMNS], hide_index=True, column_config=CHAIN_CONFIG)
    st.plotly_chart(profile_chart(table), width="stretch", key="profile")
