"""End-to-end tri-book risk ablation runner, 300-DPI chart builder, and Markdown reporter."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.portfolio_simulator import (
    PAPER_ONLY,
    SYNTHETIC_LABEL,
    load_risk_config,
    run_tri_book_ablation,
)
from src.shadow_ledger import ShadowLedger


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _shade_regimes(ax: plt.Axes, regime_labels: pd.Series, show_labels: bool = False) -> None:
    """Shade CRASH and SIDEWAYS regimes cleanly on a time-series axis."""
    crash_mask = regime_labels == "CRASH"
    sideways_mask = regime_labels == "SIDEWAYS"

    if sideways_mask.any():
        sw_dates = regime_labels.index[sideways_mask]
        ax.axvspan(
            sw_dates[0],
            sw_dates[-1],
            color="#fef3c7",
            alpha=0.35,
            label="Sideways Regime" if show_labels else None,
        )
    if crash_mask.any():
        cr_dates = regime_labels.index[crash_mask]
        ax.axvspan(
            cr_dates[0],
            cr_dates[-1],
            color="#fecaca",
            alpha=0.45,
            label="Crash Regime" if show_labels else None,
        )


def _plot_tri_book_equity(
    books: dict[str, pd.DataFrame],
    regime_labels: pd.Series,
    initial_capital: float,
    output_path: Path,
) -> None:
    _apply_style()
    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(11.2, 7.8), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    colors = {
        "Book A (Baseline)": "#b83b3b",
        "Book B (Regime Shield)": "#2b5c8f",
        "Book C (Full Risk Guard)": "#1f7a53",
    }
    widths = {
        "Book A (Baseline)": 1.8,
        "Book B (Regime Shield)": 1.9,
        "Book C (Full Risk Guard)": 2.3,
    }

    _shade_regimes(ax_eq, regime_labels, show_labels=True)
    _shade_regimes(ax_dd, regime_labels, show_labels=False)

    for name, df_b in books.items():
        ax_eq.plot(
            df_b.index,
            df_b["equity_usd"] / 1000.0,
            color=colors[name],
            linewidth=widths[name],
            label=name,
        )
        ax_dd.plot(
            df_b.index,
            df_b["drawdown_pct"],
            color=colors[name],
            linewidth=widths[name],
            label=name,
        )

    ax_eq.axhline(initial_capital / 1000.0, color="#64748b", linestyle=":", linewidth=1.1)
    ax_eq.set_ylabel("Portfolio Equity ($ Thousands)")
    ax_eq.set_title(
        f"Tri-Book Equity & Drawdown Ablation [{SYNTHETIC_LABEL} | PAPER_ONLY={PAPER_ONLY}]",
        pad=12,
    )
    ax_eq.grid(True, alpha=0.8)
    ax_eq.legend(loc="upper left", ncol=2, fontsize=8.8)

    ax_dd.axhline(-2.5, color="#7c3aed", linestyle="--", linewidth=1.1, label="-2.5% Rolling DD Gate")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_xlabel("Trading Date")
    ax_dd.grid(True, alpha=0.8)
    ax_dd.legend(loc="lower left", fontsize=8.8)
    ax_dd.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_turnover_and_costs(metrics_df: pd.DataFrame, output_path: Path) -> None:
    _apply_style()
    fig, (ax_to, ax_tc) = plt.subplots(1, 2, figsize=(11.2, 5.4), dpi=300)

    short_labels = ["Book A\n(Baseline)", "Book B\n(Regime Shield)", "Book C\n(Full Guard)"]
    colors = ["#b83b3b", "#2b5c8f", "#1f7a53"]
    x = np.arange(len(short_labels))

    turnovers = metrics_df["ann_turnover_pct"].to_numpy(dtype=np.float64)
    tc_costs = metrics_df["total_tc_usd"].to_numpy(dtype=np.float64)

    bars_to = ax_to.bar(x, turnovers, width=0.55, color=colors, alpha=0.9)
    ax_to.set_ylim(0.0, float(np.max(turnovers)) * 1.22)
    ax_to.set_xticks(x)
    ax_to.set_xticklabels(short_labels)
    ax_to.set_ylabel("Annualized One-Way Turnover (%)")
    ax_to.set_title("Annualized Turnover by Risk Architecture")
    ax_to.grid(True, axis="y", alpha=0.8)
    for bar, val in zip(bars_to, turnovers):
        ax_to.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + float(np.max(turnovers)) * 0.025,
            f"{val:,.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    bars_tc = ax_tc.bar(x, tc_costs, width=0.55, color=colors, alpha=0.9)
    ax_tc.set_ylim(0.0, float(np.max(tc_costs)) * 1.28)
    ax_tc.set_xticks(x)
    ax_tc.set_xticklabels(short_labels)
    ax_tc.set_ylabel("Cumulative 25 bps Cost Drag ($ USD)")
    ax_tc.set_title("2-Year Transaction Cost Drag (25 bps)")
    ax_tc.grid(True, axis="y", alpha=0.8)
    for bar, val in zip(bars_tc, tc_costs):
        ax_tc.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + float(np.max(tc_costs)) * 0.025,
            f"${val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    to_red = (1.0 - turnovers[2] / turnovers[0]) * 100.0 if turnovers[0] > 0 else 0.0
    tc_saved = tc_costs[0] - tc_costs[2]
    tc_red = (tc_saved / tc_costs[0]) * 100.0 if tc_costs[0] > 0 else 0.0
    ax_tc.text(
        0.97,
        0.95,
        f"Book C vs Book A\nTurnover: -{to_red:.1f}%\nTC Saved: ${tc_saved:,.0f} (-{tc_red:.1f}%)",
        transform=ax_tc.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(
        f"Rank-Hold Buffer & Regime Shield Cost Efficiency [{SYNTHETIC_LABEL} | PAPER_ONLY={PAPER_ONLY}]",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_drawdown_and_exposure(
    books: dict[str, pd.DataFrame],
    regime_labels: pd.Series,
    output_path: Path,
) -> None:
    _apply_style()
    fig, (ax_exp, ax_dd) = plt.subplots(
        2, 1, figsize=(11.2, 7.6), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.05]}
    )

    df_a = books["Book A (Baseline)"]
    df_b = books["Book B (Regime Shield)"]
    df_c = books["Book C (Full Risk Guard)"]

    _shade_regimes(ax_exp, regime_labels, show_labels=True)
    _shade_regimes(ax_dd, regime_labels, show_labels=False)

    ax_exp.step(
        df_b.index,
        df_b["exposure_pct"],
        where="post",
        color="#2b5c8f",
        linestyle="--",
        linewidth=1.7,
        label="Book B: MA50/MA100 Regime Shield",
    )
    ax_exp.step(
        df_c.index,
        df_c["exposure_pct"],
        where="post",
        color="#1f7a53",
        linewidth=2.0,
        label="Book C: Regime Shield + Circuit Breakers",
    )
    ax_exp.set_ylim(-5.0, 112.0)
    ax_exp.set_yticks([0, 25, 50, 75, 100])
    ax_exp.set_ylabel("Equity Exposure (%)")
    ax_exp.set_title(
        f"Dynamic Exposure & Drawdown Protection Timeline [{SYNTHETIC_LABEL} | PAPER_ONLY={PAPER_ONLY}]",
        pad=12,
    )
    ax_exp.grid(True, alpha=0.8)
    ax_exp.legend(loc="lower left", ncol=2, fontsize=8.6)

    ax_dd.plot(
        df_a.index,
        df_a["drawdown_pct"],
        color="#b83b3b",
        linewidth=1.7,
        label=f"Book A Baseline (Max DD: {df_a['drawdown_pct'].min():.2f}%)",
    )
    ax_dd.plot(
        df_c.index,
        df_c["drawdown_pct"],
        color="#1f7a53",
        linewidth=2.1,
        label=f"Book C Full Guard (Max DD: {df_c['drawdown_pct'].min():.2f}%)",
    )
    ax_dd.fill_between(
        df_c.index,
        df_a["drawdown_pct"],
        df_c["drawdown_pct"],
        where=(df_c["drawdown_pct"] > df_a["drawdown_pct"]),
        color="#86efac",
        alpha=0.35,
        label="Drawdown Saved by Risk Guard",
    )
    ax_dd.axhline(-2.5, color="#7c3aed", linestyle="--", linewidth=1.1, label="-2.5% Rolling DD De-leverage")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_xlabel("Trading Date")
    ax_dd.grid(True, alpha=0.8)
    ax_dd.legend(loc="lower left", ncol=2, fontsize=8.5)
    ax_dd.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _format_markdown_table(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def generate_risk_report(
    config_path: Path | str = Path("config/risk_config.json"),
    db_path: Path | str = Path("data/shadow_ledger.sqlite3"),
    ticket_dir: Path | str = Path("data/tickets"),
    report_path: Path | str = Path("reports/risk_ablation_summary.md"),
    figures_dir: Path | str = Path("reports/figures"),
) -> dict[str, Any]:
    """Run tri-book simulation, idempotent WAL shadow-ledger check, charts, and report."""
    config, sha256_hex = load_risk_config(config_path)
    ablation = run_tri_book_ablation(config)
    books = ablation["books"]
    metrics_df = ablation["metrics_df"]
    snapshot = ablation["latest_book_c_snapshot"]
    cluster_map = ablation["cluster_map"]
    regime_labels = ablation["regime_labels"]

    # Record once into WAL SQLite shadow ledger and verify idempotent skip on immediate repeat
    with ShadowLedger(db_path=db_path, config=config, config_sha256=sha256_hex) as ledger:
        first_run = ledger.record_daily_run(
            snapshot=snapshot, cluster_map=cluster_map, ticket_dir=ticket_dir
        )
        second_run = ledger.record_daily_run(
            snapshot=snapshot, cluster_map=cluster_map, ticket_dir=ticket_dir
        )

    rep_path = Path(report_path)
    fig_dir = Path(figures_dir)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig1 = fig_dir / "tri_book_equity_comparison.png"
    fig2 = fig_dir / "turnover_and_cost_savings.png"
    fig3 = fig_dir / "drawdown_and_exposure_timeline.png"

    _plot_tri_book_equity(
        books=books,
        regime_labels=regime_labels,
        initial_capital=float(config["initial_capital_usd"]),
        output_path=fig1,
    )
    _plot_turnover_and_costs(metrics_df=metrics_df, output_path=fig2)
    _plot_drawdown_and_exposure(books=books, regime_labels=regime_labels, output_path=fig3)

    row_a = metrics_df.iloc[0]
    row_c = metrics_df.iloc[2]
    dd_improvement_pct = (
        (1.0 - abs(row_c["max_drawdown_pct"]) / abs(row_a["max_drawdown_pct"])) * 100.0
        if row_a["max_drawdown_pct"] < 0
        else 0.0
    )
    turnover_reduction_pct = (
        (1.0 - row_c["ann_turnover_pct"] / row_a["ann_turnover_pct"]) * 100.0
        if row_a["ann_turnover_pct"] > 0
        else 0.0
    )
    tc_savings_usd = float(row_a["total_tc_usd"] - row_c["total_tc_usd"])

    pretty_metrics = _format_markdown_table(
        metrics_df.assign(
            final_equity_usd=lambda d: d["final_equity_usd"].map(lambda v: f"${v:,.2f}"),
            total_return_pct=lambda d: d["total_return_pct"].map(lambda v: f"{v:+.2f}%"),
            cagr_pct=lambda d: d["cagr_pct"].map(lambda v: f"{v:+.2f}%"),
            ann_vol_pct=lambda d: d["ann_vol_pct"].map(lambda v: f"{v:.2f}%"),
            sharpe_ratio=lambda d: d["sharpe_ratio"].map(lambda v: f"{v:.2f}"),
            max_drawdown_pct=lambda d: d["max_drawdown_pct"].map(lambda v: f"{v:.2f}%"),
            ann_turnover_pct=lambda d: d["ann_turnover_pct"].map(lambda v: f"{v:,.1f}%"),
            total_tc_usd=lambda d: d["total_tc_usd"].map(lambda v: f"${v:,.2f}"),
            avg_exposure_pct=lambda d: d["avg_exposure_pct"].map(lambda v: f"{v:.1f}%"),
        ).rename(
            columns={
                "book": "Book",
                "final_equity_usd": "Final Equity",
                "total_return_pct": "Total Return",
                "cagr_pct": "CAGR",
                "ann_vol_pct": "Ann Vol",
                "sharpe_ratio": "Sharpe",
                "max_drawdown_pct": "Max Drawdown",
                "ann_turnover_pct": "Ann Turnover (1W)",
                "total_tc_usd": "TC Drag (25 bps)",
                "avg_exposure_pct": "Avg Exposure",
                "max_cluster_observed": "Max Cluster",
                "risk_gate_days": "Gate Days",
            }
        )
    )

    report_md = f"""# Multi-Book Portfolio Risk Ablation & Shadow Ledger Summary

> **Execution Lock:** `PAPER_ONLY = {PAPER_ONLY}` | **Dataset:** `{SYNTHETIC_LABEL}` (40 assets across 8 correlation clusters, 504 trading days)  
> **Educational & Portfolio Notice:** All returns, allocations, and paper tickets are simulated synthetically for quantitative risk engineering demonstration only.

---

## 1. Tri-Book Ablation Results (20d Lagged Momentum @ 25 bps TC)

{pretty_metrics}

### Key Ablation Takeaways (`Book C` vs. `Book A`)
- **Max Drawdown Compression:** `{row_a['max_drawdown_pct']:.2f}%` -> `{row_c['max_drawdown_pct']:.2f}%` (**{dd_improvement_pct:.1f}%** drawdown reduction)
- **One-Way Annualized Turnover Reduction:** `{row_a['ann_turnover_pct']:,.1f}%` -> `{row_c['ann_turnover_pct']:,.1f}%` (**-{turnover_reduction_pct:.1f}%** churn)
- **Cumulative Transaction Cost Savings (25 bps):** `${row_a['total_tc_usd']:,.2f}` -> `${row_c['total_tc_usd']:,.2f}` (**${tc_savings_usd:,.2f}** saved)
- **Cluster Concentration Bound:** Unconstrained `Book A` reached `{int(row_a['max_cluster_observed'])}` assets in a single cluster; `Book C` strictly enforced `<= {config['max_assets_per_cluster']}` (`{int(row_c['max_cluster_observed'])}` max observed).

![Tri-Book Equity and Drawdown Comparison](figures/tri_book_equity_comparison.png)

---

## 2. Turnover Reduction & Transaction Cost Savings

`Book C` replaces naive strict Top-10 rebalancing with a **Rank-Hold Turnover Buffer** (enter Top-`{config['top_n_buy']}`, hold until rank falls below Top-`{config['rank_hold_exit_threshold']}`), cutting unnecessary rank-whipsaw trades during sideways market regimes.

![Turnover and Cost Savings](figures/turnover_and_cost_savings.png)

---

## 3. Dynamic Regime Exposure & Circuit-Breaker Timeline

`Book C` layers **Daily Hard Stop** (`{config['daily_hard_stop_pct']:.1f}%`), **Weekly Circuit Breaker** (`{config['weekly_circuit_breaker_pct']:.1f}%`), and **Rolling Drawdown De-leveraging** (`{config['rolling_drawdown_deleverage_pct']:.1f}%` -> `0.5x` multiplier) on top of the lagged **MA50/MA100 Regime Cash Shield** (`100%` Bull / `50%` Sideways / `25%` Crash with `{config['regime_confirm_days']}`-day confirmation).

![Drawdown and Exposure Timeline](figures/drawdown_and_exposure_timeline.png)

---

## 4. WAL-Mode SQLite Shadow Ledger & Manifest Audit

| Integrity / Operational Check | Observed Result |
| --- | --- |
| Configuration Source | `config/risk_config.json` |
| Hard `PAPER_ONLY` Lock | `{first_run['preflight']['paper_only']}` |
| Config SHA-256 Manifest | `{sha256_hex[:16]}...` |
| SQLite Journal Mode | `{first_run['preflight']['journal_mode'].upper()}` |
| SQLite `PRAGMA integrity_check` | `{first_run['preflight']['integrity']}` |
| Shadow Ledger Database | `data/shadow_ledger.sqlite3` |
| Latest Recorded Ticket Date | `{first_run['run_date']}` |
| Initial `--once` Pass Status | `{first_run['status']}` (`{first_run['orders_generated']}` paper orders) |
| Repeat `--once` Idempotency Check | `{second_run['status']}` (`{second_run['orders_generated']}` duplicate orders) |
| Daily Markdown Ticket Artifact | `data/tickets/paper_ticket_{first_run['run_date']}.md` |

---

## 5. Limitations & Assumptions

1. **Synthetic Universe:** Returns are produced by a deterministic multi-regime factor simulator (`SYNTHETIC_DEMO`) without real-world corporate actions, borrow fees, or intraday liquidity gaps.
2. **Transaction Cost Model:** Uses a flat `{config['transaction_cost_bps']:.0f}` bps linear cost per dollar traded (`sum(|w_target - w_drifted|)`) rather than market-impact square-root slippage.
3. **Paper Execution Only:** `PAPER_ONLY = True` is enforced in both module constants and SQLite `CHECK` constraints; no live broker adapters exist in this repository.
"""

    rep_path.write_text(report_md, encoding="utf-8")

    return {
        "metrics_df": metrics_df,
        "first_ledger_run": first_run,
        "second_ledger_run": second_run,
        "report_path": str(rep_path),
        "figures": [str(fig1), str(fig2), str(fig3)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run tri-book portfolio risk ablation, shadow ledger, and report builder."
    )
    parser.add_argument(
        "--config",
        default="config/risk_config.json",
        help="Path to risk_config.json",
    )
    args = parser.parse_args()
    out = generate_risk_report(config_path=args.config)
    m = out["metrics_df"].set_index("book")
    print(
        f"Ablation complete | "
        f"Book A MaxDD={m.loc['Book A (Baseline)', 'max_drawdown_pct']:.2f}% "
        f"TO={m.loc['Book A (Baseline)', 'ann_turnover_pct']:.1f}% | "
        f"Book C MaxDD={m.loc['Book C (Full Risk Guard)', 'max_drawdown_pct']:.2f}% "
        f"TO={m.loc['Book C (Full Risk Guard)', 'ann_turnover_pct']:.1f}% | "
        f"Ledger={out['first_ledger_run']['status']}->{out['second_ledger_run']['status']}"
    )


if __name__ == "__main__":
    main()
