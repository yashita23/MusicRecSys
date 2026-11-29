"""Bảng kết quả chính trên test, 3 lần chạy (ticket #26, spec §7 Bảng kết quả chính).

    python -m src.eval.main_table --input /kaggle/input --out /kaggle/working/out [--runs 0 1 2]

Bảy cấu hình (CONFIGS), theo GLOSSARY: hai baseline (Popularity, item-kNN liền kề) và ba mô hình gu (ALS, item2vec,
SASRec) chỉ theo gu (α = 1); mô hình gu tốt nhất theo NDCG@10 val (ALS) + mix theo luật ở (w, α) của #25; ALS + mix
học ở α của #25. Mỗi lần chạy r học lại mọi mô hình với random_seed = r (ALS, item2vec dùng tham số đã chọn trong
{model}_params.json; SASRec và mix học dùng tham số của #16, #23), rồi chấm test:
- độ chính xác: mọi phiên test, xếp lại cả 100 ứng viên theo điểm cuối;
- độ mượt: chuỗi tham lam 10 bài từ 2.000 phiên test cố định (random_seed 42), baseline và α = 1 sinh theo cùng cách.

Test chỉ chấm một lần, sau khi đã chốt cấu hình: từ chối chạy nếu mix_params.json không phải do grid search #25 chọn
trên ALS. Mỗi (cấu hình, lần chạy) ghi vào main_runs.csv ngay khi xong, kèm cài đặt của lần chấm; chạy lại cùng cài
đặt thì bỏ qua những dòng đã có (Kaggle ngắt giữa chừng vẫn chạy tiếp được), khác cài đặt thì từ chối, để kết quả
thử nhanh không trộn vào kết quả thật. Cuối cùng ghi main_table.csv (trung bình ± độ lệch chuẩn) và fig_tradeoff.png
(đường đánh đổi trên val từ grid.csv của #25, kèm các điểm test của bảng chính).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.grid import LEARNED, RULE, SeedCandidates
from src.eval.smoothness import smoothness
from src.eval.sweep import MAX_NDCG_DROP, N_SMOOTH, RANDOM_SEED, smoothness_seeds
from src.export_artifacts import MIX_PARAMS, TEST, MixParams, find_file
from src.features.track_features import TrackFeatures
from src.models.base import TasteModel
from src.models.item_knn import ItemKNN
from src.models.popularity import Popularity
from src.rerank.combine import MixScorer
from src.rerank.generate import generate_chains
from src.rerank.mix_rule import MixWeights, RuleMix

BEST_TASTE = "als"  # mô hình gu có NDCG@10 val cao nhất (#14–#16); cũng là mô hình #25 chọn cấu hình và app dùng


COMPONENTS = tuple(f.name for f in dataclasses.fields(MixWeights))  # bpm, key, energy: thành phần của điểm mix theo luật
WEIGHT_COLUMNS = tuple(f"w_{name}" for name in COMPONENTS)  # cột trọng số trong bảng (trống với dòng không dùng luật)


@dataclasses.dataclass(frozen=True)
class ConfigSpec:
    """Một dòng của bảng chính (#26) hoặc bảng ablation (#27): tên, mô hình gu, loại mix (None: chỉ theo gu, α = 1),
    nhãn để đọc (hình, bản in), và trọng số của mix theo luật (None: trọng số #25 đã chọn; ablation đặt trọng số riêng,
    vẫn giữ α của #25)."""

    name: str
    taste: str
    mix: str | None
    label: str
    weights: MixWeights | None = None

    def rule_weights(self, chosen: MixWeights) -> MixWeights:
        """Trọng số mix theo luật của dòng này: của riêng dòng (ablation) hoặc chosen (#25)."""
        return self.weights if self.weights is not None else chosen

    def weight_columns(self, chosen: MixWeights) -> dict[str, float | None]:
        """Cột w_bpm, w_key, w_energy của dòng: trọng số mix theo luật, hoặc trống nếu dòng không dùng luật."""
        w = self.rule_weights(chosen) if self.mix == RULE else None
        return {col: (None if w is None else getattr(w, name)) for col, name in zip(WEIGHT_COLUMNS, COMPONENTS)}


# Các dòng của bảng chính theo spec §7, theo thứ tự trong bảng
SPECS = (
    ConfigSpec("popularity", "popularity", None, "Popularity"),
    ConfigSpec("itemknn", "itemknn", None, "item-kNN liền kề"),
    ConfigSpec("als", "als", None, "ALS"),
    ConfigSpec("item2vec", "item2vec", None, "item2vec"),
    ConfigSpec("sasrec", "sasrec", None, "SASRec"),
    ConfigSpec(f"{BEST_TASTE}+{RULE}", BEST_TASTE, RULE, "ALS + mix theo luật"),
    ConfigSpec(f"{BEST_TASTE}+{LEARNED}", BEST_TASTE, LEARNED, "ALS + mix học"),
)
SPEC_OF = {spec.name: spec for spec in SPECS}
CONFIGS = tuple(spec.name for spec in SPECS)
KEYS = ("config", "run")
# giống nhau mọi lần chạy: summarize giữ nguyên, không lấy trung bình
DESCRIPTORS = ("alpha", *WEIGHT_COLUMNS, "n_sessions", "n_pairs")
SETTINGS = "settings"  # cột của main_runs.csv: cài đặt của lần chấm (JSON), để không trộn kết quả khác cài đặt
RUNS = (0, 1, 2)
GRID_SOURCE = "grid search #25"  # đầu chuỗi source của mix_params.json do src.eval.grid ghi: "grid search #25: <mô hình>, …"
RUNS_FILE, TABLE_FILE, FIGURE_FILE, GRID_FILE = "main_runs.csv", "main_table.csv", "fig_tradeoff.png", "grid.csv"


def no_mix(current_track_id: str, candidate_ids: Sequence[str]) -> np.ndarray:
    """Điểm mix 0 cho mọi ứng viên: với α = 1 điểm cuối chỉ còn gu_norm (dòng chỉ theo gu)."""
    del current_track_id
    return np.zeros(len(candidate_ids))


def evaluate_config(
    model: TasteModel,
    tracks: pd.DataFrame,
    eval_targets: pd.DataFrame,
    mix: MixScorer | None,
    alpha: float,
    n_smooth: int = N_SMOOTH,
    random_seed: int = RANDOM_SEED,
) -> dict:
    """Một cấu hình trên test: độ chính xác trên mọi phiên test (xếp lại cả 100 ứng viên theo điểm cuối),
    độ mượt trên chuỗi tham lam 10 bài từ n_smooth phiên test cố định (random_seed). mix = None: chỉ theo gu."""
    mix = no_mix if mix is None else mix
    cands = SeedCandidates.build(model, eval_targets[eval_targets["split"] == TEST])
    acc = cands.accuracy(cands.mix_scores(mix), alpha)
    seeds = smoothness_seeds(eval_targets, n_smooth, random_seed, split=TEST)
    smooth = smoothness(generate_chains(model, seeds, mix, alpha), TrackFeatures.from_tracks(tracks))
    return {"alpha": alpha, "hit_rate": acc.hit_rate, "ndcg": acc.ndcg, "mrr": acc.mrr, "n_sessions": acc.n_sessions,
            **asdict(smooth)}


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mỗi cấu hình một dòng: n_runs, các cột mô tả (alpha, n_sessions, n_pairs), rồi <chỉ số>_mean và <chỉ số>_std
    (độ lệch chuẩn mẫu, ddof = 1; NaN khi chỉ có một lần chạy) qua các lần chạy. Thứ tự dòng theo CONFIGS; chỉ số là
    mọi cột số trừ run và cột mô tả."""
    metrics = [c for c in runs.columns
               if c not in KEYS + DESCRIPTORS and pd.api.types.is_numeric_dtype(runs[c])]
    grouped = runs.groupby("config", sort=False)
    table = pd.DataFrame({"n_runs": grouped.size()})
    for d in DESCRIPTORS:
        if d in runs:
            table[d] = grouped[d].first()
    for m in metrics:
        table[f"{m}_mean"] = grouped[m].mean()
        table[f"{m}_std"] = grouped[m].std(ddof=1)
    order = [c for c in CONFIGS if c in table.index] + [c for c in table.index if c not in CONFIGS]
    return table.loc[order].rename_axis("config").reset_index()


# --- Dữ liệu, cấu hình đã chốt và mô hình của một lần chạy ---


@dataclasses.dataclass(frozen=True)
class Inputs:
    """Dữ liệu và cấu hình #25 đã chốt, đọc một lần cho mọi lần chạy."""

    tracks: pd.DataFrame
    sessions: pd.DataFrame
    eval_targets: pd.DataFrame
    params: dict[str, dict]  # mô hình có embedding (als, item2vec) → tham số đã chọn ({model}_params.json)
    rule_weights: MixWeights
    rule_alpha: float
    learned_alpha: float
    mix_source: str
    grid: pd.DataFrame | None  # grid.csv của #25 (để vẽ hình); None nếu không đọc

    @classmethod
    def load(cls, root: str | Path, embedding_models: Sequence[str] = ("als", "item2vec"), with_grid: bool = True) -> Inputs:
        """Đọc dữ liệu, cấu hình #25 và chỉ những file cần: {model}_params.json của embedding_models, grid.csv nếu with_grid."""
        root = Path(root)
        mix = MixParams.load(find_file(root, MIX_PARAMS))
        if not mix.source.startswith(f"{GRID_SOURCE}: {BEST_TASTE},") or mix.learned_alpha is None:
            raise ValueError(f"{MIX_PARAMS} chưa phải cấu hình do {GRID_SOURCE} chọn trên val với {BEST_TASTE} "
                             f"(source: {mix.source!r}, learned.alpha: {mix.learned_alpha}); chạy notebook 15 trước, "
                             f"test chỉ chấm một lần")
        params = {m: json.loads(find_file(root, f"{m}_params.json").read_text(encoding="utf-8"))["params"]
                  for m in embedding_models}
        return cls(
            pd.read_parquet(find_file(root, "tracks.parquet")), pd.read_parquet(find_file(root, "sessions.parquet")),
            pd.read_parquet(find_file(root, "eval_targets.parquet")), params, mix.rule_weights, mix.rule_alpha,
            mix.learned_alpha, mix.source, pd.read_csv(find_file(root, GRID_FILE)) if with_grid else None,
        )


@dataclasses.dataclass(frozen=True)
class Training:
    """Ghi đè điều kiện dừng của SASRec (#16) và mix học (#23). Chỉ để thử nhanh trên dữ liệu giả: chạy thật để None."""

    sasrec_max_epochs: int | None = None
    sasrec_minutes: float | None = None
    mix_max_epochs: int | None = None
    mix_minutes: float | None = None


def _override(params, **values):
    return dataclasses.replace(params, **{k: v for k, v in values.items() if v is not None})


def _als(data: Inputs, random_seed: int, training: Training) -> TasteModel:
    from src.models.als import ALS, ALSParams  # nhập muộn: cần implicit (Kaggle phải pip install)
    return ALS(ALSParams(**data.params["als"]), random_seed=random_seed).fit(data.sessions).taste


def _item2vec(data: Inputs, random_seed: int, training: Training) -> TasteModel:
    from src.models.item2vec import Item2Vec, Item2VecParams  # nhập muộn: cần gensim
    return Item2Vec(Item2VecParams(**data.params["item2vec"]), random_seed=random_seed).fit(data.sessions).taste


def _sasrec(data: Inputs, random_seed: int, training: Training) -> TasteModel:
    from src.models.sasrec.model import SASRec, SASRecParams  # nhập muộn: cần torch
    params = _override(SASRecParams(), max_epochs=training.sasrec_max_epochs, minutes=training.sasrec_minutes)
    return SASRec(params, random_seed=random_seed).fit(data.sessions, data.eval_targets)


# mô hình gu (ConfigSpec.taste) → cách học cho một lần chạy
TASTE_BUILDERS: dict[str, Callable[[Inputs, int, Training], TasteModel]] = {
    "popularity": lambda data, random_seed, training: Popularity().fit(data.sessions),
    "itemknn": lambda data, random_seed, training: ItemKNN().fit(data.sessions),
    "als": _als,
    "item2vec": _item2vec,
    "sasrec": _sasrec,
}


class RunModels:
    """Mô hình của một lần chạy, học khi cần lần đầu (chạy tiếp sau khi ngắt thì không học lại mô hình đã chấm xong)."""

    def __init__(self, inputs: Inputs, run: int, training: Training, log: Callable[[str], None]):
        self.inputs, self.run, self.training, self.log = inputs, run, training, log
        self._tastes: dict[str, TasteModel] = {}
        self._learned: MixScorer | None = None

    def _log_time(self, what: str, t0: float) -> None:
        self.log(f"lần chạy {self.run}: học {what} xong, {time.perf_counter() - t0:.0f} giây")

    def taste(self, name: str) -> TasteModel:
        if name not in self._tastes:
            t0 = time.perf_counter()
            self._tastes[name] = TASTE_BUILDERS[name](self.inputs, self.run, self.training)
            self._log_time(name, t0)
        return self._tastes[name]

    def learned_mix(self) -> MixScorer:
        if self._learned is None:
            from src.rerank.mix_learned import LearnedMix  # nhập muộn: mix_learned_train cần torch
            from src.rerank.mix_learned_train import MixTrainParams, train
            t0, data, t = time.perf_counter(), self.inputs, self.training
            params = _override(MixTrainParams(), max_epochs=t.mix_max_epochs, minutes=t.mix_minutes)
            self._learned = LearnedMix(data.tracks, train(data.tracks, data.sessions, params, random_seed=self.run).encoders)
            self._log_time(LEARNED, t0)
        return self._learned

    def config(self, spec: ConfigSpec) -> tuple[TasteModel, MixScorer | None, float]:
        """(mô hình gu, điểm mix, α) của một dòng bảng."""
        taste = self.taste(spec.taste)
        if spec.mix == RULE:
            return taste, RuleMix(self.inputs.tracks, spec.rule_weights(self.inputs.rule_weights)), self.inputs.rule_alpha
        if spec.mix == LEARNED:
            return taste, self.learned_mix(), self.inputs.learned_alpha
        return taste, None, 1.0


def run_settings(inputs: Inputs, n_smooth: int, random_seed: int, training: Training) -> str:
    """Cài đặt của một lần chấm (JSON): cấu hình #25, mẫu đo độ mượt, ghi đè huấn luyện."""
    return json.dumps({"mix_source": inputs.mix_source, "rule_weights": asdict(inputs.rule_weights),
                       "rule_alpha": inputs.rule_alpha, "learned_alpha": inputs.learned_alpha, "n_smooth": n_smooth,
                       "random_seed": random_seed, "training": asdict(training)}, ensure_ascii=False, sort_keys=True)


def score_runs(inputs: Inputs, out_dir: str | Path, runs: Sequence[int] = RUNS, n_smooth: int = N_SMOOTH,
               random_seed: int = RANDOM_SEED, training: Training = Training(),
               log: Callable[[str], None] = print, specs: Sequence[ConfigSpec] = SPECS,
               runs_file: str = RUNS_FILE) -> pd.DataFrame:
    """Chấm mọi (cấu hình trong specs, lần chạy) chưa có trong runs_file, ghi thêm từng dòng ngay khi xong; trả về cả
    bảng. runs_file đã có dòng với cài đặt khác (vd. bản thử nhanh) thì báo lỗi thay vì trộn kết quả."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / runs_file
    settings = run_settings(inputs, n_smooth, random_seed, training)
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(table) and (SETTINGS not in table or (table[SETTINGS] != settings).any()):
        raise ValueError(f"{path} đã có kết quả với cài đặt khác; dùng thư mục --out khác hoặc xóa file này. "
                         f"Cài đặt lần này: {settings}")
    done = set(zip(table["config"], table["run"].astype(int))) if len(table) else set()
    rows = table.to_dict("records")
    for run in runs:
        models = RunModels(inputs, run, training, log)
        for spec in specs:
            if (spec.name, run) in done:
                continue
            model, mix, alpha = models.config(spec)
            t0 = time.perf_counter()
            row = {"config": spec.name, "run": run, **spec.weight_columns(inputs.rule_weights),
                   **evaluate_config(model, inputs.tracks, inputs.eval_targets, mix, alpha, n_smooth, random_seed),
                   SETTINGS: settings}
            rows.append(row)
            table = pd.DataFrame(rows)
            table.to_csv(path, index=False)
            log(f"lần chạy {run}: {spec.name} NDCG@10 {row['ndcg']:.4f}, tỉ lệ cặp mix được {row['mixable_pct']:.2f}% "
                f"({time.perf_counter() - t0:.0f} giây)")
    return table


# --- Hình đường đánh đổi bản cuối ---


def plot_final_tradeoff(grid: pd.DataFrame, table: pd.DataFrame, path: str | Path) -> Path:
    """Trái: đường đánh đổi trên val (grid.csv #25) cho mix theo luật (bộ w đã chọn) và mix học, theo α; điểm khoanh là
    cấu hình đã chọn, đường ngang là ngưỡng NDCG −10%. Phải: các dòng của bảng chính trên test (trung bình ± độ lệch chuẩn)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    chosen_rule = grid[(grid["mix"] == RULE) & grid["chosen"].astype(bool)].iloc[0]
    same_w = np.ones(len(grid), dtype=bool)
    for col in ("w_bpm", "w_key", "w_energy"):
        same_w &= np.isclose(grid[col].fillna(-1.0), chosen_rule[col])
    curves = {RULE: grid[(grid["mix"] == RULE) & same_w], LEARNED: grid[grid["mix"] == LEARNED]}
    colors = {RULE: "#c0504d", LEARNED: "#3b6ea5", None: "#555555"}
    names = {RULE: f"mix theo luật (w {chosen_rule['w_bpm']:g}/{chosen_rule['w_key']:g}/{chosen_rule['w_energy']:g})",
             LEARNED: "mix học"}
    for kind, curve in curves.items():
        if curve.empty:
            continue
        curve = curve.sort_values("alpha")
        left.plot(curve["mixable_pct"], curve["ndcg"], marker="o", color=colors[kind], label=names[kind])
        pick = curve[curve["chosen"].astype(bool)]
        left.scatter(pick["mixable_pct"], pick["ndcg"], s=180, facecolors="none", edgecolors=colors[kind], linewidths=2,
                     zorder=3)
        for _, row in pick.iterrows():
            left.annotate(f"α={row['alpha']:.1f}", (row["mixable_pct"], row["ndcg"]), textcoords="offset points",
                          xytext=(6, 6), fontsize=8, color=colors[kind])
    at_one = grid.loc[(grid["mix"] == RULE) & np.isclose(grid["alpha"], 1.0), "ndcg"].iloc[0]
    left.axhline((1 - MAX_NDCG_DROP) * at_one, color="gray", linestyle="--", linewidth=1,
                 label=f"NDCG giảm {MAX_NDCG_DROP:.0%} so với α = 1")
    left.set_xlabel("Tỉ lệ cặp mix được (%), chuỗi 10 bài")
    left.set_ylabel("NDCG@10 (val, 2.000 phiên)")
    left.set_title("Đường đánh đổi trên val (#25), điểm khoanh: cấu hình đã chọn")

    for _, row in table.iterrows():
        spec = SPEC_OF.get(row["config"])
        right.errorbar(row["mixable_pct_mean"], row["ndcg_mean"], xerr=row["mixable_pct_std"], yerr=row["ndcg_std"],
                       fmt="o", color=colors[spec.mix if spec else None], capsize=3)
        left_side = row["config"] == BEST_TASTE  # ALS chỉ theo gu nằm sát ALS + mix học: ghi nhãn bên trái
        right.annotate(spec.label if spec else row["config"], (row["mixable_pct_mean"], row["ndcg_mean"]),
                       textcoords="offset points", xytext=(-8 if left_side else 8, -3), fontsize=8,
                       ha="right" if left_side else "left")
    right.margins(x=0.12, y=0.08)  # chừa chỗ cho nhãn, không đè lên tiêu đề
    right.set_xlabel("Tỉ lệ cặp mix được (%), chuỗi 10 bài")
    right.set_ylabel("NDCG@10 (test)")
    right.set_title("Bảng chính trên test (trung bình ± độ lệch chuẩn)")
    for ax in (left, right):
        ax.grid(alpha=0.3)
    left.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


@dataclasses.dataclass(frozen=True)
class TableJob:
    """Một bảng chấm trên test theo lần chạy: bảng chính (#26) hoặc ablation (#27). Phần khác nhau giữa hai CLI."""

    description: str
    specs: Callable[[Inputs], Sequence[ConfigSpec]]  # các dòng của bảng, tính từ cấu hình #25
    runs_file: str
    table_file: str
    embedding_models: tuple[str, ...]  # {model}_params.json cần đọc
    with_grid: bool                    # cần grid.csv (để vẽ hình)
    training_flags: bool               # có ghi đè huấn luyện SASRec/mix học để thử nhanh
    columns: tuple[str, ...]           # cột in ra cuối cùng
    finish: Callable[[Inputs, pd.DataFrame, Path], None] | None = None  # việc thêm sau khi có bảng (vẽ hình)


def run_job(job: TableJob, argv: list[str] | None = None) -> pd.DataFrame:
    """CLI chung: đọc input, chấm mọi (dòng, lần chạy) còn thiếu, ghi bảng trung bình ± độ lệch chuẩn, in kết quả."""
    ap = argparse.ArgumentParser(description=job.description)
    files = ", ".join(["tracks, sessions, eval_targets", *(f"{m}_params.json" for m in job.embedding_models),
                       "mix_params.json" + (" và grid.csv của #25" if job.with_grid else " của #25")])
    ap.add_argument("--input", required=True, help=f"Thư mục gốc chứa {files}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, nargs="+", default=list(RUNS), help="Các lần chạy (cũng là random_seed)")
    ap.add_argument("--n-smooth", type=int, default=N_SMOOTH, help="Số phiên test để sinh chuỗi đo độ mượt")
    ap.add_argument("--random-seed", type=int, default=RANDOM_SEED, help="random_seed của mẫu phiên đo độ mượt")
    if job.training_flags:
        quick = "chỉ để thử nhanh trên dữ liệu giả, không dùng khi chấm test thật"
        ap.add_argument("--sasrec-max-epochs", type=int, help=f"Ghi đè SASRecParams.max_epochs ({quick})")
        ap.add_argument("--sasrec-minutes", type=float, help=f"Ghi đè SASRecParams.minutes ({quick})")
        ap.add_argument("--mix-max-epochs", type=int, help=f"Ghi đè MixTrainParams.max_epochs ({quick})")
        ap.add_argument("--mix-minutes", type=float, help=f"Ghi đè MixTrainParams.minutes ({quick})")
    args = ap.parse_args(argv)
    training = (Training(args.sasrec_max_epochs, args.sasrec_minutes, args.mix_max_epochs, args.mix_minutes)
                if job.training_flags else Training())
    t0 = time.perf_counter()
    try:
        inputs = Inputs.load(args.input, job.embedding_models, job.with_grid)
        specs = job.specs(inputs)
        runs = score_runs(inputs, args.out, args.runs, args.n_smooth, args.random_seed, training, specs=specs,
                          runs_file=job.runs_file)
    except ValueError as e:
        ap.error(str(e))
    table = summarize(runs)
    out = Path(args.out)
    table.to_csv(out / job.table_file, index=False)
    if job.finish is not None:
        job.finish(inputs, table, out)
    print(table[[c for c in job.columns if c in table]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    complete = set(table.loc[table["n_runs"] >= len(RUNS), "config"])
    incomplete = [s.name for s in specs if s.name not in complete]
    if incomplete:
        print(f"CẢNH BÁO: cần {len(RUNS)} lần chạy cho mỗi dòng; chưa đủ ở {incomplete}")
    print(f"{time.perf_counter() - t0:.0f} giây")
    return table


MAIN_JOB = TableJob(
    description="Bảng kết quả chính trên test, 3 lần chạy (#26)",
    specs=lambda inputs: SPECS,
    runs_file=RUNS_FILE,
    table_file=TABLE_FILE,
    embedding_models=("als", "item2vec"),
    with_grid=True,
    training_flags=True,
    columns=("config", "n_runs", "alpha", "ndcg_mean", "ndcg_std", "hit_rate_mean", "mrr_mean", "mixable_pct_mean",
             "mixable_pct_std", "key_compatible_pct_mean", "bpm_delta_pct_mean", "energy_gap_mean"),
    finish=lambda inputs, table, out: plot_final_tradeoff(inputs.grid, table, out / FIGURE_FILE),
)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    return run_job(MAIN_JOB, argv)


if __name__ == "__main__":
    main()
