"""Ablation BPM, tông, năng lượng của điểm mix theo luật trên test, 3 lần chạy (ticket #27, spec §7 Ablation).

    python -m src.eval.ablation --input /kaggle/input --out /kaggle/working/out [--runs 0 1 2]

Bỏ lần lượt s_bpm, s_key, s_energy khỏi điểm mix theo luật (trọng số còn lại chuẩn hóa cho tổng bằng 1), giữ nguyên
mô hình gu (ALS) và α của #25. Kèm hai dòng mốc: ALS chỉ theo gu (α = 1) và đủ luật (w của #25), cùng cách chấm với
bảng chính #26 (src/eval/main_table.py): mỗi lần chạy học lại ALS với random_seed = số lần chạy; độ chính xác trên mọi
phiên test, độ mượt trên chuỗi tham lam 10 bài từ 2.000 phiên test cố định. Chạy tiếp sau khi ngắt và từ chối trộn
kết quả khác cài đặt như #26. Ghi ablation_runs.csv (từng lần chạy) và ablation.csv (trung bình ± độ lệch chuẩn).
"""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd

from src.eval.grid import RULE
from src.eval.main_table import BEST_TASTE, RUNS, ConfigSpec, Inputs, score_runs, summarize
from src.eval.sweep import N_SMOOTH, RANDOM_SEED
from src.rerank.mix_rule import MixWeights

COMPONENTS = tuple(f.name for f in fields(MixWeights))  # bpm, key, energy
COMPONENT_LABELS = {"bpm": "BPM", "key": "tông", "energy": "năng lượng"}
RUNS_FILE, TABLE_FILE = "ablation_runs.csv", "ablation.csv"


def ablated_weights(weights: MixWeights) -> dict[str, MixWeights]:
    """Thành phần → trọng số khi bỏ thành phần đó (đặt 0) rồi chuẩn hóa lại cho tổng bằng 1, theo thứ tự COMPONENTS."""
    out = {}
    for name in COMPONENTS:
        kept = {k: (0.0 if k == name else v) for k, v in asdict(weights).items()}
        total = sum(kept.values())
        if total <= 0:
            raise ValueError(f"bỏ {name} khỏi {weights} thì không còn thành phần nào có trọng số")
        out[name] = MixWeights(**{k: v / total for k, v in kept.items()})
    return out


def ablation_specs(weights: MixWeights) -> tuple[ConfigSpec, ...]:
    """Các dòng của bảng ablation: hai dòng mốc rồi bỏ từng thành phần của weights (trọng số #25)."""
    full = f"{BEST_TASTE}+{RULE}"
    return (
        ConfigSpec(BEST_TASTE, BEST_TASTE, None, "ALS (không mix)"),
        ConfigSpec(full, BEST_TASTE, RULE, "ALS + đủ luật", weights),
        *(ConfigSpec(f"{full}-{name}", BEST_TASTE, RULE, f"ALS + luật bỏ {COMPONENT_LABELS[name]}", w)
          for name, w in ablated_weights(weights).items()),
    )


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description="Ablation BPM, tông, năng lượng của điểm mix theo luật trên test (#27)")
    ap.add_argument("--input", required=True, help="Như bảng chính #26: tracks, sessions, eval_targets, als_params.json, "
                    "item2vec_params.json, mix_params.json và grid.csv của #25")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, nargs="+", default=list(RUNS), help="Các lần chạy (cũng là random_seed)")
    ap.add_argument("--n-smooth", type=int, default=N_SMOOTH, help="Số phiên test để sinh chuỗi đo độ mượt")
    ap.add_argument("--random-seed", type=int, default=RANDOM_SEED, help="random_seed của mẫu phiên đo độ mượt")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        inputs = Inputs.load(args.input)
        specs = ablation_specs(inputs.rule_weights)
        runs = score_runs(inputs, args.out, args.runs, args.n_smooth, args.random_seed, specs=specs, runs_file=RUNS_FILE)
    except ValueError as e:
        ap.error(str(e))
    table = summarize(runs)
    table.to_csv(Path(args.out) / TABLE_FILE, index=False)
    cols = ["config", "n_runs", "alpha", "w_bpm", "w_key", "w_energy", "ndcg_mean", "ndcg_std", "mixable_pct_mean",
            "mixable_pct_std", "key_compatible_pct_mean", "bpm_delta_pct_mean", "energy_gap_mean"]
    print(table[[c for c in cols if c in table]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    incomplete = [s.name for s in specs if s.name not in set(table.loc[table["n_runs"] >= len(RUNS), "config"])]
    if incomplete:
        print(f"CẢNH BÁO: cần {len(RUNS)} lần chạy cho mỗi dòng; chưa đủ ở {incomplete}")
    print(f"{time.perf_counter() - t0:.0f} giây")
    return table


if __name__ == "__main__":
    main()
