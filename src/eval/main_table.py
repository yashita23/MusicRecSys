"""Bảng kết quả chính trên test, 3 lần chạy (ticket #26, spec §7 Bảng kết quả chính).

    python -m src.eval.main_table --input /kaggle/input --out /kaggle/working/out [--runs 0 1 2]

Bảy cấu hình (CONFIGS): Popularity, item-kNN liền kề, ALS, item2vec, SASRec chỉ theo gu (α = 1); mô hình gu tốt nhất
theo NDCG@10 val (ALS) + mix theo luật ở (w, α) của #25; ALS + mix học ở α của #25. Mỗi lần chạy r học lại mọi mô hình
với random_seed = r (ALS, item2vec dùng tham số đã chọn trong {model}_params.json; SASRec và mix học dùng tham số của
#16, #23), rồi chấm test:
- độ chính xác: mọi phiên test, xếp lại cả 100 ứng viên theo điểm cuối;
- độ mượt: chuỗi tham lam 10 bài từ 2.000 phiên test cố định (random_seed 42), baseline và α = 1 sinh theo cùng cách.

Test chỉ chấm một lần, sau khi đã chốt cấu hình: từ chối chạy nếu mix_params.json không phải do grid search #25 ghi.
Mỗi (cấu hình, lần chạy) ghi vào main_runs.csv ngay khi xong; chạy lại thì bỏ qua những dòng đã có (Kaggle ngắt giữa
chừng vẫn chạy tiếp được). Cuối cùng ghi main_table.csv (trung bình ± độ lệch chuẩn) và fig_tradeoff.png (đường
đánh đổi trên val từ grid.csv của #25, kèm các điểm test của bảng chính).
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
from src.eval.sweep import MAX_NDCG_DROP, N_SMOOTH, RANDOM_SEED, val_sample
from src.export_artifacts import MIX_PARAMS, TEST, MixParams, find_file, find_optional_file
from src.features.track_features import TrackFeatures
from src.models.base import TasteModel
from src.rerank.combine import MixScorer
from src.rerank.generate import generate_chains
from src.rerank.mix_rule import RuleMix

# Các dòng của bảng chính theo spec §7: năm mô hình chỉ theo gu (α = 1), rồi mô hình gu tốt nhất (ALS) + từng loại mix
CONFIGS = ("popularity", "itemknn", "als", "item2vec", "sasrec", "als+rule", "als+learned")
BEST_TASTE = "als"  # mô hình gu có NDCG@10 val cao nhất (#14–#16); cũng là mô hình #25 chọn cấu hình và app dùng
KEYS = ("config", "run")
DESCRIPTORS = ("alpha", "n_sessions", "n_pairs")  # giống nhau mọi lần chạy: summarize giữ nguyên, không lấy trung bình
RUNS = (0, 1, 2)
GRID_SOURCE = "grid search #25"  # đầu chuỗi source của mix_params.json do src.eval.grid ghi
RUNS_FILE, TABLE_FILE, FIGURE_FILE = "main_runs.csv", "main_table.csv", "fig_tradeoff.png"
LABELS = {"popularity": "Popularity", "itemknn": "item-kNN liền kề", "als": "ALS", "item2vec": "item2vec",
          "sasrec": "SASRec", "als+rule": "ALS + mix theo luật", "als+learned": "ALS + mix học"}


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
    test = eval_targets[eval_targets["split"] == TEST]
    cands = SeedCandidates.build(model, test)
    acc = cands.accuracy(cands.mix_scores(mix), alpha)
    seeds = [list(seed) for seed in val_sample(eval_targets, n_smooth, random_seed, split=TEST)["seed_track_ids"]]
    smooth = smoothness(generate_chains(model, seeds, mix, alpha), TrackFeatures.from_tracks(tracks))
    return {"alpha": alpha, "hit_rate": acc.hit_rate, "ndcg": acc.ndcg, "mrr": acc.mrr, "n_sessions": acc.n_sessions,
            **asdict(smooth)}


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mỗi cấu hình một dòng: n_runs, các cột mô tả (alpha, n_sessions, n_pairs), rồi <chỉ số>_mean và <chỉ số>_std (độ lệch chuẩn mẫu,
    ddof = 1) qua các lần chạy. Thứ tự dòng theo CONFIGS; chỉ số là mọi cột số trừ run và cột mô tả."""
    metrics = [c for c in runs.columns
               if c not in KEYS + DESCRIPTORS and pd.api.types.is_numeric_dtype(runs[c])]
    grouped = runs.groupby("config", sort=False)
    table = pd.DataFrame({"n_runs": grouped.size()})
    for d in DESCRIPTORS:
        if d in runs:
            table[d] = grouped[d].first()
    for m in metrics:
        table[f"{m}_mean"] = grouped[m].mean()
        table[f"{m}_std"] = grouped[m].std(ddof=1).fillna(0.0)
    order = [c for c in CONFIGS if c in table.index] + [c for c in table.index if c not in CONFIGS]
    return table.loc[order].rename_axis("config").reset_index()


# --- Học mô hình cho một lần chạy ---


@dataclasses.dataclass(frozen=True)
class Inputs:
    """Dữ liệu và cấu hình đã chốt, đọc một lần cho mọi lần chạy."""

    tracks: pd.DataFrame
    sessions: pd.DataFrame
    eval_targets: pd.DataFrame
    params: dict[str, dict]  # als, item2vec → tham số đã chọn ({model}_params.json)
    mix: MixParams           # cấu hình #25
    grid: pd.DataFrame | None  # grid.csv của #25 (để vẽ hình), None nếu không có

    @classmethod
    def load(cls, root: str | Path) -> Inputs:
        root = Path(root)
        mix = MixParams.load(find_file(root, MIX_PARAMS))
        if not mix.source.startswith(GRID_SOURCE) or mix.learned_alpha is None:
            raise ValueError(f"{MIX_PARAMS} chưa phải cấu hình do {GRID_SOURCE} chọn trên val (source: {mix.source!r}, "
                             f"learned.alpha: {mix.learned_alpha}); chạy notebook 15 trước, test chỉ chấm một lần")
        params = {m: json.loads(find_file(root, f"{m}_params.json").read_text(encoding="utf-8"))["params"]
                  for m in ("als", "item2vec")}
        grid_path = find_optional_file(root, "grid.csv")
        return cls(
            pd.read_parquet(find_file(root, "tracks.parquet")), pd.read_parquet(find_file(root, "sessions.parquet")),
            pd.read_parquet(find_file(root, "eval_targets.parquet")), params, mix,
            None if grid_path is None else pd.read_csv(grid_path),
        )


@dataclasses.dataclass(frozen=True)
class Training:
    """Ghi đè điều kiện dừng của SASRec (#16) và mix học (#23), để thử nhanh; None là giữ tham số mặc định."""

    sasrec_max_epochs: int | None = None
    sasrec_minutes: float | None = None
    mix_max_epochs: int | None = None
    mix_minutes: float | None = None


def _override(params, **values):
    return dataclasses.replace(params, **{k: v for k, v in values.items() if v is not None})


class RunModels:
    """Mô hình của một lần chạy, học khi cần lần đầu (chạy tiếp sau khi ngắt thì không học lại mô hình đã chấm xong)."""

    def __init__(self, inputs: Inputs, run: int, training: Training, log: Callable[[str], None]):
        self.inputs, self.run, self.training, self.log = inputs, run, training, log
        self._cache: dict[str, object] = {}

    def _get(self, name: str, build: Callable[[], object]) -> object:
        if name not in self._cache:
            t0 = time.perf_counter()
            self._cache[name] = build()
            self.log(f"lần chạy {self.run}: học {name} xong, {time.perf_counter() - t0:.0f} giây")
        return self._cache[name]

    def taste(self, name: str) -> TasteModel:
        data, seed = self.inputs, self.run

        def build() -> TasteModel:
            if name == "popularity":
                from src.models.popularity import Popularity
                return Popularity().fit(data.sessions)
            if name == "itemknn":
                from src.models.item_knn import ItemKNN
                return ItemKNN().fit(data.sessions)
            if name == "als":
                from src.models.als import ALS, ALSParams
                return ALS(ALSParams(**data.params["als"]), random_seed=seed).fit(data.sessions).taste
            if name == "item2vec":
                from src.models.item2vec import Item2Vec, Item2VecParams
                return Item2Vec(Item2VecParams(**data.params["item2vec"]), random_seed=seed).fit(data.sessions).taste
            if name == "sasrec":
                from src.models.sasrec.model import SASRec, SASRecParams
                t = self.training
                params = _override(SASRecParams(), max_epochs=t.sasrec_max_epochs, minutes=t.sasrec_minutes)
                return SASRec(params, random_seed=seed).fit(data.sessions, data.eval_targets)
            raise KeyError(name)

        return self._get(name, build)  # type: ignore[return-value]

    def mix(self, kind: str) -> MixScorer:
        data = self.inputs
        if kind == RULE:
            return RuleMix(data.tracks, data.mix.rule_weights)

        def build() -> MixScorer:
            from src.rerank.mix_learned import LearnedMix
            from src.rerank.mix_learned_train import MixTrainParams, train
            t = self.training
            params = _override(MixTrainParams(), max_epochs=t.mix_max_epochs, minutes=t.mix_minutes)
            return LearnedMix(data.tracks, train(data.tracks, data.sessions, params, random_seed=self.run).encoders)

        return self._get(LEARNED, build)  # type: ignore[return-value]

    def config(self, config: str) -> tuple[TasteModel, MixScorer | None, float]:
        """(mô hình gu, điểm mix, α) của một dòng bảng chính."""
        if config == f"{BEST_TASTE}+{RULE}":
            return self.taste(BEST_TASTE), self.mix(RULE), self.inputs.mix.rule_alpha
        if config == f"{BEST_TASTE}+{LEARNED}":
            return self.taste(BEST_TASTE), self.mix(LEARNED), float(self.inputs.mix.learned_alpha)  # type: ignore[arg-type]
        return self.taste(config), None, 1.0


def score_runs(inputs: Inputs, out_dir: str | Path, runs: Sequence[int] = RUNS, n_smooth: int = N_SMOOTH,
               random_seed: int = RANDOM_SEED, training: Training = Training(),
               log: Callable[[str], None] = print) -> pd.DataFrame:
    """Chấm mọi (cấu hình, lần chạy) chưa có trong main_runs.csv, ghi thêm từng dòng ngay khi xong; trả về cả bảng."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / RUNS_FILE
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=list(KEYS))
    done = set(zip(table["config"], table["run"].astype(int)))
    for run in runs:
        models = RunModels(inputs, run, training, log)
        for config in CONFIGS:
            if (config, run) in done:
                continue
            model, mix, alpha = models.config(config)
            t0 = time.perf_counter()
            row = {"config": config, "run": run, **evaluate_config(model, inputs.tracks, inputs.eval_targets, mix, alpha,
                                                                    n_smooth, random_seed)}
            table = pd.concat([table, pd.DataFrame([row])], ignore_index=True) if len(table) else pd.DataFrame([row])
            table.to_csv(path, index=False)
            log(f"lần chạy {run}: {config} NDCG@10 {row['ndcg']:.4f}, tỉ lệ cặp mix được {row['mixable_pct']:.2f}% "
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
    curves = {
        RULE: grid[(grid["mix"] == RULE) & np.isclose(grid["w_bpm"], chosen_rule["w_bpm"])
                   & np.isclose(grid["w_key"], chosen_rule["w_key"]) & np.isclose(grid["w_energy"], chosen_rule["w_energy"])],
        LEARNED: grid[grid["mix"] == LEARNED],
    }
    colors = {RULE: "#c0504d", LEARNED: "#3b6ea5"}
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

    for i, row in table.reset_index(drop=True).iterrows():
        config = row["config"]
        color = colors[RULE] if config.endswith(RULE) else colors[LEARNED] if config.endswith(LEARNED) else "#555555"
        right.errorbar(row["mixable_pct_mean"], row["ndcg_mean"], xerr=row["mixable_pct_std"], yerr=row["ndcg_std"],
                       fmt="o", color=color, capsize=3)
        right.annotate(LABELS.get(config, config), (row["mixable_pct_mean"], row["ndcg_mean"]), textcoords="offset points",
                       xytext=(6, 4 + 6 * (i % 2)), fontsize=8)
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


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description="Bảng kết quả chính trên test, 3 lần chạy (#26)")
    ap.add_argument("--input", required=True, help="Thư mục gốc chứa tracks, sessions, eval_targets, als_params.json, "
                    "item2vec_params.json, mix_params.json và grid.csv của #25")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, nargs="+", default=list(RUNS), help="Các lần chạy (cũng là random_seed)")
    ap.add_argument("--n-smooth", type=int, default=N_SMOOTH, help="Số phiên test để sinh chuỗi đo độ mượt")
    ap.add_argument("--random-seed", type=int, default=RANDOM_SEED, help="random_seed của mẫu phiên đo độ mượt")
    ap.add_argument("--sasrec-max-epochs", type=int)
    ap.add_argument("--sasrec-minutes", type=float)
    ap.add_argument("--mix-max-epochs", type=int)
    ap.add_argument("--mix-minutes", type=float)
    args = ap.parse_args(argv)
    try:
        inputs = Inputs.load(args.input)
    except ValueError as e:
        ap.error(str(e))
    training = Training(args.sasrec_max_epochs, args.sasrec_minutes, args.mix_max_epochs, args.mix_minutes)
    t0 = time.perf_counter()
    runs = score_runs(inputs, args.out, args.runs, args.n_smooth, args.random_seed, training)
    table = summarize(runs)
    out = Path(args.out)
    table.to_csv(out / TABLE_FILE, index=False)
    if inputs.grid is not None:
        plot_final_tradeoff(inputs.grid, table, out / FIGURE_FILE)
    else:
        print(f"không có grid.csv của #25 dưới --input: bỏ qua {FIGURE_FILE}")
    cols = ["config", "n_runs", "alpha", "ndcg_mean", "ndcg_std", "hit_rate_mean", "mrr_mean", "mixable_pct_mean",
            "mixable_pct_std", "key_compatible_pct_mean", "bpm_delta_pct_mean", "energy_gap_mean"]
    print(table[[c for c in cols if c in table]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"{time.perf_counter() - t0:.0f} giây")
    return table


if __name__ == "__main__":
    main()
