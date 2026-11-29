"""Ablation BPM, tông, năng lượng của điểm mix theo luật trên test, 3 lần chạy (ticket #27, spec §7 Ablation).

    python -m src.eval.ablation --input /kaggle/input --out /kaggle/working/out [--runs 0 1 2]

Bỏ lần lượt s_bpm, s_key, s_energy khỏi điểm mix theo luật (trọng số còn lại chuẩn hóa cho tổng bằng 1), giữ nguyên
mô hình gu (ALS) và α của #25. Kèm hai dòng mốc: ALS chỉ theo gu (α = 1) và đủ luật (w của #25), cùng cách chấm với
bảng chính #26 (src/eval/main_table.py): mỗi lần chạy học lại ALS với random_seed = số lần chạy; độ chính xác trên mọi
phiên test, độ mượt trên chuỗi tham lam 10 bài từ 2.000 phiên test cố định. Chạy tiếp sau khi ngắt và từ chối trộn
kết quả khác cài đặt như #26. Ghi ablation_runs.csv (từng lần chạy) và ablation.csv (trung bình ± độ lệch chuẩn).
"""
from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from src.eval.grid import RULE
from src.eval.main_table import BEST_TASTE, COMPONENTS, ConfigSpec, Inputs, TableJob, run_job
from src.rerank.mix_rule import MixWeights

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


def _specs(inputs: Inputs) -> tuple[ConfigSpec, ...]:
    return ablation_specs(inputs.rule_weights)


ABLATION_JOB = TableJob(
    description="Ablation BPM, tông, năng lượng của điểm mix theo luật trên test (#27)",
    specs=_specs,
    runs_file=RUNS_FILE,
    table_file=TABLE_FILE,
    embedding_models=(BEST_TASTE,),  # chỉ ALS: không cần item2vec_params.json
    with_grid=False,                 # không vẽ hình: không cần grid.csv
    training_flags=False,            # chỉ học ALS
    columns=("config", "n_runs", "alpha", "w_bpm", "w_key", "w_energy", "ndcg_mean", "ndcg_std", "mixable_pct_mean",
             "mixable_pct_std", "key_compatible_pct_mean", "bpm_delta_pct_mean", "energy_gap_mean"),
)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    return run_job(ABLATION_JOB, argv)


if __name__ == "__main__":
    main()
