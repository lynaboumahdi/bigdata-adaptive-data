from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class SelectorConfig:
    epochs: int = 10
    batch_size: int = 100
    access: str = "rand"
    ram_budget_mb: float | None = None
    include_convert: bool = False


def aggregate_benchmark_medians(
    bench_df: pd.DataFrame,
    convert_s: dict[str, float] | None = None,
) -> pd.DataFrame:
    metric_cols = [c for c in bench_df.columns if c not in ("loader", "run")]
    med = bench_df.groupby("loader", as_index=False)[metric_cols].median()
    conv_map = convert_s or {}
    med["convert_s"] = med["loader"].map(conv_map).fillna(0.0)
    med["mem_used_mb"] = med[["peak_init_mb", "ram_epoch_mb"]].max(axis=1)
    return med


def select_rule_based(
    med_df: pd.DataFrame,
    config: SelectorConfig,
) -> tuple[pd.Series | None, pd.DataFrame]:
    df = med_df.copy()
    if "mem_used_mb" not in df.columns:
        df["mem_used_mb"] = df[["peak_init_mb", "ram_epoch_mb"]].max(axis=1)
    if "convert_s" not in df.columns:
        df["convert_s"] = 0.0

    if config.ram_budget_mb is not None:
        feasible = df[df["mem_used_mb"] <= config.ram_budget_mb].copy()
        if feasible.empty:
            return None, df
    else:
        feasible = df.copy()

    conv = feasible["convert_s"] if config.include_convert else 0.0
    feasible["total_cost_s"] = feasible["init_s"] + conv + config.epochs * feasible["epoch_s"]
    batch_col = f"{config.access}_{config.batch_size}"
    feasible["batch_ref_s"] = feasible[batch_col] if batch_col in feasible.columns else np.nan
    ranked = feasible.sort_values(["total_cost_s", "mem_used_mb"]).reset_index(drop=True)
    return ranked.iloc[0], ranked


def train_ml_selector(
    scale_df: pd.DataFrame,
    target: str = "rand_100",
    alpha: float = 1.0,
) -> Pipeline:
    features = ["loader", "n_images"]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["loader"]),
        ("num", StandardScaler(), ["n_images"]),
    ])
    model = make_pipeline(pre, Ridge(alpha=alpha))
    model.fit(scale_df[features], scale_df[target])
    return model


def evaluate_ml_vs_oracle(
    model: Pipeline,
    test_df: pd.DataFrame,
    target: str = "rand_100",
) -> pd.DataFrame:
    features = ["loader", "n_images"]
    pred_df = test_df.assign(pred=model.predict(test_df[features]))
    rows = []
    for (scale, n_img), grp in pred_df.groupby(["scale", "n_images"]):
        oracle_row = grp.sort_values(target).iloc[0]
        picked_loader = grp.sort_values("pred").iloc[0]["loader"]
        picked_val = grp.loc[grp["loader"] == picked_loader, target].iloc[0]
        csv_val = grp.loc[grp["loader"] == "csv", target].iloc[0]
        rows.append({
            "scale": scale,
            "n_images": n_img,
            "oracle": oracle_row["loader"],
            "ml_pick": picked_loader,
            "regret_vs_oracle": (picked_val - oracle_row[target]) / max(oracle_row[target], 1e-9),
            "speedup_vs_csv": csv_val / max(picked_val, 1e-9),
        })
    return pd.DataFrame(rows)


def load_partie3_results(root: str | Path = "..") -> tuple[pd.DataFrame, pd.DataFrame]:
    root_path = Path(root).resolve()
    bench = pd.read_csv(root_path / "results/partie3/runs_benchmark.csv")
    scale = pd.read_csv(root_path / "results/partie3/runs_scalabilite.csv")
    return bench, scale
