"""
Publication-ready figures (300 DPI PNG + vector PDF) for Track A (EnCoDe).

Generates the 5 planned figures from saved CSVs in results/track_a/:
1. fig1_leakage_ladder
2. fig2_target_and_floor_diagnostic
3. fig3_model_and_featureset_comparison
4. fig4_grouped_xai_and_ablation
5. fig5_stability_heatmap
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def _setup_style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
    })
    return plt


def _save_fig(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")


def plot_leakage_ladder(ladder_df, out_dir: str | Path) -> None:
    """Fig 1: 4-regime R^2 comparison across target transforms."""
    import numpy as np

    plt = _setup_style()
    regimes = ["random", "vector_grouped", "program_grouped", "strict_grouped"]
    labels = ["Random", "Vector-Grouped", "Program-Grouped", "Strict-Grouped"]
    targets = [t for t in ("log1p", "ln") if t in ladder_df["target_mode"].unique()]

    fig, axes = plt.subplots(1, len(targets), figsize=(6.2 * len(targets), 4.6), sharey=True)
    if len(targets) == 1:
        axes = [axes]

    colors = {"ridge": "#64748B", "random_forest": "#0F766E", "xgboost": "#1D4ED8", "lightgbm": "#D97706"}
    for ax, tmode in zip(axes, targets):
        sub = ladder_df[ladder_df["target_mode"] == tmode]
        for mname in sub["model"].unique():
            msub = sub[sub["model"] == mname]
            means = [msub[msub["regime"] == r]["r2"].mean() for r in regimes]
            stds = [msub[msub["regime"] == r]["r2"].std() for r in regimes]
            x = np.arange(len(regimes))
            ax.errorbar(x, means, yerr=stds, marker="o", linewidth=2, capsize=4, label=mname, color=colors.get(mname))
        ax.set_xticks(range(len(regimes)))
        ax.set_xticklabels(labels, rotation=15)
        ax.set_title(f"Target: {tmode}(E)")
        ax.set_ylabel("Test Vault R²")
        ax.axhline(0.0, color="#94A3B8", linewidth=0.8, linestyle=":")
        ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("Leakage Ladder: R² Across Splitting Regimes (Mean ± SD Across 5 Seeds)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, Path(out_dir), "fig1_leakage_ladder")
    plt.close(fig)


def plot_target_and_floor_diagnostic(raw_energies, out_dir: str | Path) -> None:
    """Fig 2: log1p(E) vs ln(E) distributions and low-energy floor diagnostic."""
    import numpy as np

    plt = _setup_style()
    e = np.asarray(raw_energies, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    axes[0].hist(np.log1p(e), bins=50, color="#1D4ED8", alpha=0.8, edgecolor="white")
    axes[0].set_title("log1p(E) Distribution (97% Compressed Near 0)")
    axes[0].set_xlabel("log1p(Energy [J])")
    axes[0].set_ylabel("Block Count")

    ln_e = np.log(np.clip(e, 1e-12, None))
    axes[1].hist(ln_e, bins=50, color="#0F766E", alpha=0.8, edgecolor="white")
    axes[1].axvspan(np.log(2e-5), np.log(5e-5), color="#F59E0B", alpha=0.25, label="Measurement Floor [2e-5, 5e-5 J]")
    axes[1].set_title("ln(E) Distribution & Low-Energy Floor")
    axes[1].set_xlabel("ln(Energy [J])")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    _save_fig(fig, Path(out_dir), "fig2_target_and_floor_diagnostic")
    plt.close(fig)


def plot_model_and_featureset_comparison(vault_metrics_df, out_dir: str | Path) -> None:
    """Fig 3: Model comparison across F1/F2/F3 and Diagnostic D1/D2 on strict_grouped."""
    import numpy as np

    plt = _setup_style()
    agg = vault_metrics_df.groupby(["feature_set", "model"])[["r2", "mae"]].mean().reset_index()
    fsets = list(agg["feature_set"].unique())
    models = list(agg["model"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(fsets))
    width = 0.8 / max(1, len(models))

    for idx, m in enumerate(models):
        msub = agg[agg["model"] == m].set_index("feature_set")
        r2s = [msub.loc[fs, "r2"] if fs in msub.index else 0.0 for fs in fsets]
        maes = [msub.loc[fs, "mae"] if fs in msub.index else 0.0 for fs in fsets]
        offset = (idx - (len(models) - 1) / 2.0) * width
        axes[0].bar(x + offset, r2s, width=width, label=m)
        axes[1].bar(x + offset, maes, width=width, label=m)

    for ax, ylabel, title in [
        (axes[0], "Test Vault R² on ln(E)", "R² by Feature Set & Model"),
        (axes[1], "Test Vault MAE on ln(E)", "MAE on ln(E) (Lower is Better)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(fsets, rotation=18, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.tight_layout()
    _save_fig(fig, Path(out_dir), "fig3_model_and_featureset_comparison")
    plt.close(fig)


def plot_grouped_xai_and_ablation(
    grouped_shap_df,
    ablation_df,
    out_dir: str | Path,
) -> None:
    """Fig 4: Mean grouped TreeSHAP importance & one-family-at-a-time delta R^2."""
    plt = _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    shap_agg = grouped_shap_df.groupby("group_name")["importance"].mean().sort_values(ascending=True)
    axes[0].barh(shap_agg.index, shap_agg.values, color="#1D4ED8", alpha=0.85)
    axes[0].set_title("Grouped TreeSHAP Importance (Semantic Families)")
    axes[0].set_xlabel("Mean |Summed SHAP| on Held-Out Folds")

    abl_sub = ablation_df[ablation_df["dropped_family"] != "none_full"]
    abl_agg = abl_sub.groupby("dropped_family")["delta_r2"].mean().sort_values(ascending=True)
    bar_cols = ["#DC2626" if v < 0 else "#0F766E" for v in abl_agg.values]
    axes[1].barh(abl_agg.index, abl_agg.values, color=bar_cols, alpha=0.85)
    axes[1].axvline(0.0, color="#475569", linewidth=0.9)
    axes[1].set_title("One-Family-at-a-Time Ablation (ΔR² vs. Full F3)")
    axes[1].set_xlabel("Mean ΔR² When Dropped (Negative = Helpful Family)")

    fig.tight_layout()
    _save_fig(fig, Path(out_dir), "fig4_grouped_xai_and_ablation")
    plt.close(fig)


def plot_stability_heatmap(stability_summary_df, out_dir: str | Path) -> None:
    """Fig 5: Kendall's tau explanation stability across ungrouped vs. grouped levels."""
    plt = _setup_style()
    piv = stability_summary_df.pivot(index="level", columns="comparison_type", values="kendall_tau_mean")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    im = ax.imshow(piv.values, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=15)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_title("Explanation Stability (Mean Kendall's τ)")

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            txt = f"{val:.2f}" if not (val != val) else "N/A"
            ax.text(j, i, txt, ha="center", va="center", color="white" if val > 0.6 else "#0F172A", fontweight="bold")

    fig.colorbar(im, ax=ax, label="Kendall's τ")
    fig.tight_layout()
    _save_fig(fig, Path(out_dir), "fig5_stability_heatmap")
    plt.close(fig)
