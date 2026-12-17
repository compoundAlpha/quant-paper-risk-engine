"""Multi-book portfolio simulator with institutional risk guardrails (PAPER_ONLY = True)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

PAPER_ONLY: Final[bool] = True
SYNTHETIC_LABEL: Final[str] = "SYNTHETIC_DEMO"


class PaperOnlyViolationError(RuntimeError):
    """Raised whenever PAPER_ONLY safety lock is missing, False, or bypassed."""


def assert_paper_only(config: dict[str, Any]) -> None:
    """Enforce hard-locked PAPER_ONLY=True execution across code and configuration."""
    if PAPER_ONLY is not True:
        raise PaperOnlyViolationError("Module-level PAPER_ONLY constant must remain True.")
    if config.get("PAPER_ONLY") is not True:
        raise PaperOnlyViolationError(
            "Execution blocked: config['PAPER_ONLY'] must be boolean true."
        )


def load_risk_config(
    config_path: Path | str = Path("config/risk_config.json"),
) -> tuple[dict[str, Any], str]:
    """Load JSON risk configuration, verify PAPER_ONLY lock, and return (config, sha256)."""
    path = Path(config_path)
    raw_bytes = path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    config = json.loads(raw_bytes.decode("utf-8"))
    assert_paper_only(config)
    return config, sha256_hex


def generate_synthetic_universe(config: dict[str, Any]) -> dict[str, Any]:
    """Generate a deterministic 40-asset synthetic universe across Bull, Sideways, and Crash regimes."""
    assert_paper_only(config)

    seed = int(config.get("seed", 42))
    n_assets = int(config.get("universe_size", 40))
    n_clusters = int(config.get("num_clusters", 8))
    warmup_days = int(config.get("warmup_days", 100))
    sim_days = int(config.get("simulation_days", 504))
    total_days = warmup_days + sim_days

    rng = np.random.default_rng(seed)

    assets = [f"SYNTH_{i + 1:02d}" for i in range(n_assets)]
    cluster_names = [f"CLUSTER_{chr(65 + c)}" for c in range(n_clusters)]
    cluster_map: dict[str, str] = {
        asset: cluster_names[idx % n_clusters] for idx, asset in enumerate(assets)
    }
    asset_cluster_idx = np.array([idx % n_clusters for idx in range(n_assets)], dtype=np.int64)

    dates = pd.bdate_range("2023-08-14", periods=total_days)

    # Regime schedule over total_days (eval starts at index warmup_days)
    # Evaluation window (504 days): Bull (190d) -> Sideways (125d) -> Crash (80d) -> Recovery (109d)
    b1 = warmup_days + 190
    b2 = b1 + 125
    b3 = b2 + 80

    regime_labels = np.empty(total_days, dtype=object)
    regime_labels[:warmup_days] = "WARMUP"
    regime_labels[warmup_days:b1] = "BULL"
    regime_labels[b1:b2] = "SIDEWAYS"
    regime_labels[b2:b3] = "CRASH"
    regime_labels[b3:] = "RECOVERY"

    # Persistent factor betas & mild cross-sectional momentum tilt
    mkt_beta = rng.uniform(0.75, 1.25, size=n_assets)
    # Give clusters A & B slightly higher beta so unconstrained Top-10 tends to crowd in bull runs
    mkt_beta[asset_cluster_idx <= 1] += 0.22

    # Smooth time-varying cluster alpha cycles so momentum works in Bull/Recovery and rotates in Sideways
    returns_mat = np.empty((total_days, n_assets), dtype=np.float64)
    cluster_alpha_state = rng.normal(0.0, 0.0005, size=n_clusters)

    for t in range(total_days):
        phase = regime_labels[t]
        if phase == "WARMUP":
            mkt_mu, mkt_vol, clus_vol, idio_vol, persist = 0.00065, 0.0045, 0.0030, 0.0050, 0.90
        elif phase == "BULL":
            mkt_mu, mkt_vol, clus_vol, idio_vol, persist = 0.00080, 0.0050, 0.0035, 0.0055, 0.92
        elif phase == "SIDEWAYS":
            mkt_mu, mkt_vol, clus_vol, idio_vol, persist = 0.00002, 0.0055, 0.0055, 0.0110, 0.55
        elif phase == "CRASH":
            mkt_mu, mkt_vol, clus_vol, idio_vol, persist = -0.00320, 0.0125, 0.0075, 0.0085, 0.75
        else:  # RECOVERY
            mkt_mu, mkt_vol, clus_vol, idio_vol, persist = 0.00125, 0.0060, 0.0040, 0.0060, 0.90

        mkt_shock = rng.normal(mkt_mu, mkt_vol)
        cluster_alpha_state = persist * cluster_alpha_state + rng.normal(
            0.0, clus_vol * 0.25, size=n_clusters
        )
        cluster_shocks = cluster_alpha_state + rng.normal(0.0, clus_vol, size=n_clusters)
        idio_shocks = rng.normal(0.0, idio_vol, size=n_assets)

        daily_r = mkt_beta * mkt_shock + cluster_shocks[asset_cluster_idx] + idio_shocks
        returns_mat[t] = np.clip(daily_r, -0.18, 0.18)

    returns_df = pd.DataFrame(returns_mat, index=dates, columns=assets)
    prices_df = 100.0 * (1.0 + returns_df).cumprod()
    benchmark = prices_df.mean(axis=1)

    return {
        "prices": prices_df,
        "returns": returns_df,
        "benchmark": benchmark,
        "cluster_map": cluster_map,
        "regime_labels": pd.Series(regime_labels, index=dates, name="synthetic_phase"),
        "eval_start_idx": warmup_days,
    }


def compute_regime_exposure_series(
    benchmark: pd.Series,
    ma_fast: int = 50,
    ma_slow: int = 100,
    confirm_days: int = 2,
    exposures: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute lagged MA50/MA100 Regime Cash Shield with N-day whipsaw confirmation.

    Signals at close ``t - 1`` govern day ``t`` target exposure (strictly zero look-ahead).
    """
    exp_map = exposures or {"BULL": 1.0, "SIDEWAYS": 0.5, "CRASH": 0.25}
    p_lag = benchmark.shift(1)
    ma_f = benchmark.rolling(ma_fast, min_periods=ma_fast).mean().shift(1)
    ma_s = benchmark.rolling(ma_slow, min_periods=ma_slow).mean().shift(1)

    raw_states: list[str] = []
    for p_val, f_val, s_val in zip(p_lag, ma_f, ma_s):
        if pd.isna(p_val) or pd.isna(f_val) or pd.isna(s_val):
            raw_states.append("SIDEWAYS")
        elif p_val > f_val and f_val > s_val:
            raw_states.append("BULL")
        elif p_val < f_val and f_val < s_val:
            raw_states.append("CRASH")
        else:
            raw_states.append("SIDEWAYS")

    confirmed_states: list[str] = []
    current_state = raw_states[0] if raw_states else "SIDEWAYS"
    candidate_state = current_state
    streak = 0

    for raw in raw_states:
        if raw == current_state:
            candidate_state = current_state
            streak = 0
        else:
            if raw == candidate_state:
                streak += 1
            else:
                candidate_state = raw
                streak = 1
            if streak >= confirm_days:
                current_state = candidate_state
                streak = 0
        confirmed_states.append(current_state)

    out = pd.DataFrame(
        {
            "raw_regime": raw_states,
            "confirmed_regime": confirmed_states,
        },
        index=benchmark.index,
    )
    out["base_exposure"] = out["confirmed_regime"].map(exp_map).astype(float)
    return out


def select_target_weights(
    momentum_scores: pd.Series,
    prev_holdings: set[str],
    cluster_map: dict[str, str],
    top_n: int = 10,
    rank_hold_threshold: int | None = None,
    max_per_cluster: int | None = None,
    target_exposure: float = 1.0,
) -> tuple[dict[str, float], dict[str, int]]:
    """Select target portfolio weights with optional Rank-Hold Buffer and Correlation Cluster Cap."""
    valid_scores = momentum_scores.dropna().sort_values(ascending=False)
    ranked_assets = list(valid_scores.index)
    rank_map = {asset: idx + 1 for idx, asset in enumerate(ranked_assets)}

    selected: list[str] = []
    cluster_counts: dict[str, int] = {}

    def _can_add(asset: str) -> bool:
        if len(selected) >= top_n:
            return False
        if max_per_cluster is not None:
            c = cluster_map[asset]
            if cluster_counts.get(c, 0) >= max_per_cluster:
                return False
        return True

    def _add(asset: str) -> None:
        selected.append(asset)
        c = cluster_map[asset]
        cluster_counts[c] = cluster_counts.get(c, 0) + 1

    # Step 1: Retain existing holdings still within rank_hold_threshold (sorted by rank)
    if rank_hold_threshold is not None and prev_holdings:
        retained_candidates = [
            asset
            for asset in ranked_assets
            if asset in prev_holdings and rank_map[asset] <= rank_hold_threshold
        ]
        for asset in retained_candidates:
            if _can_add(asset):
                _add(asset)

    # Step 2: Fill remaining slots from highest-ranked non-selected candidates
    for asset in ranked_assets:
        if asset in selected:
            continue
        if _can_add(asset):
            _add(asset)
        if len(selected) >= top_n:
            break

    if not selected or target_exposure <= 0.0:
        return {}, cluster_counts

    w_each = float(target_exposure) / len(selected)
    weights = {asset: w_each for asset in selected}
    return weights, cluster_counts


def evaluate_circuit_breakers(
    prev_daily_ret_pct: float,
    prev_weekly_ret_pct: float,
    prev_rolling_dd_pct: float,
    in_weekly_halt: bool,
    is_new_week: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate daily hard stop, weekly circuit breaker, and rolling DD de-leveraging."""
    daily_stop = float(config["daily_hard_stop_pct"])
    weekly_stop = float(config["weekly_circuit_breaker_pct"])
    dd_trigger = float(config["rolling_drawdown_deleverage_pct"])
    delev_mult = float(config.get("deleverage_multiplier", 0.5))

    weekly_halt = False if is_new_week else bool(in_weekly_halt)

    if weekly_halt:
        return {
            "exposure_scale": 0.0,
            "weekly_halt": True,
            "gate_status": "WEEKLY_HALT_ACTIVE",
        }
    if prev_weekly_ret_pct <= weekly_stop:
        return {
            "exposure_scale": 0.0,
            "weekly_halt": True,
            "gate_status": "WEEKLY_CIRCUIT_BREAKER",
        }
    if prev_daily_ret_pct <= daily_stop:
        return {
            "exposure_scale": 0.0,
            "weekly_halt": False,
            "gate_status": "DAILY_HARD_STOP",
        }
    if prev_rolling_dd_pct <= dd_trigger:
        return {
            "exposure_scale": delev_mult,
            "weekly_halt": False,
            "gate_status": "ROLLING_DD_DELEVERAGE",
        }
    return {
        "exposure_scale": 1.0,
        "weekly_halt": False,
        "gate_status": "NORMAL",
    }


def _simulate_single_book(
    book_name: str,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    momentum: pd.DataFrame,
    regime_df: pd.DataFrame,
    cluster_map: dict[str, str],
    eval_start_idx: int,
    config: dict[str, Any],
    use_regime_shield: bool,
    use_rank_hold: bool,
    use_cluster_cap: bool,
    use_circuit_breakers: bool,
) -> dict[str, Any]:
    """Run daily lagged simulation for a single portfolio book."""
    assets = list(prices.columns)
    n_assets = len(assets)
    asset_to_idx = {a: i for i, a in enumerate(assets)}

    init_cap = float(config["initial_capital_usd"])
    tc_rate = float(config["transaction_cost_bps"]) / 10000.0
    top_n = int(config["top_n_buy"])
    rank_hold = int(config["rank_hold_exit_threshold"]) if use_rank_hold else None
    cluster_cap = int(config["max_assets_per_cluster"]) if use_cluster_cap else None
    dd_win = int(config.get("rolling_dd_window_days", 63))

    eval_dates = prices.index[eval_start_idx:]
    equity = init_cap
    peak_equity = init_cap
    prev_weights_vec = np.zeros(n_assets, dtype=np.float64)
    prev_holdings: set[str] = set()
    in_weekly_halt = False

    equity_hist: list[float] = []
    daily_ret_hist: list[float] = []
    exposure_hist: list[float] = []
    one_way_turnover_hist: list[float] = []
    tc_cost_usd_hist: list[float] = []
    gate_hist: list[str] = []
    regime_hist: list[str] = []
    max_cluster_hist: list[int] = []

    week_start_equity = init_cap
    prev_iso_week: tuple[int, int] | None = None
    last_target_weights: dict[str, float] = {}
    last_cluster_counts: dict[str, int] = {}

    for step, dt in enumerate(eval_dates):
        iso = dt.isocalendar()
        curr_week = (int(iso.year), int(iso.week))
        is_new_week = prev_iso_week is not None and curr_week != prev_iso_week
        if prev_iso_week is None or is_new_week:
            week_start_equity = equity
        prev_iso_week = curr_week

        # Lagged regime exposure
        if use_regime_shield:
            base_exp = float(regime_df.loc[dt, "base_exposure"])
            regime_label = str(regime_df.loc[dt, "confirmed_regime"])
        else:
            base_exp = 1.0
            regime_label = "ALWAYS_INVESTED"

        # Circuit breakers based strictly on realized metrics through t - 1
        if use_circuit_breakers and step > 0:
            prev_daily_ret_pct = daily_ret_hist[-1] * 100.0
            prev_weekly_ret_pct = (equity / week_start_equity - 1.0) * 100.0
            recent_eq = equity_hist[-dd_win:]
            roll_peak = max(init_cap, max(recent_eq))
            prev_rolling_dd_pct = (equity / roll_peak - 1.0) * 100.0
            cb = evaluate_circuit_breakers(
                prev_daily_ret_pct=prev_daily_ret_pct,
                prev_weekly_ret_pct=prev_weekly_ret_pct,
                prev_rolling_dd_pct=prev_rolling_dd_pct,
                in_weekly_halt=in_weekly_halt,
                is_new_week=is_new_week,
                config=config,
            )
            in_weekly_halt = bool(cb["weekly_halt"])
            exp_scale = float(cb["exposure_scale"])
            gate_status = str(cb["gate_status"])
        else:
            exp_scale = 1.0
            gate_status = "NORMAL"

        target_exp = base_exp * exp_scale

        # Strictly lagged momentum from t - 1
        mom_lag = momentum.loc[dt]
        target_w_dict, cluster_counts = select_target_weights(
            momentum_scores=mom_lag,
            prev_holdings=prev_holdings,
            cluster_map=cluster_map,
            top_n=top_n,
            rank_hold_threshold=rank_hold,
            max_per_cluster=cluster_cap,
            target_exposure=target_exp,
        )

        # Preserve Rank-Hold holdings memory if temporarily halted at 0 exposure
        if target_exp > 0.0:
            prev_holdings = set(target_w_dict.keys())

        target_vec = np.zeros(n_assets, dtype=np.float64)
        for asset, w in target_w_dict.items():
            target_vec[asset_to_idx[asset]] = w

        # Traded gross notional vs drifted start-of-day weights
        gross_traded = float(np.sum(np.abs(target_vec - prev_weights_vec)))
        # Exclude day-0 initial cash deployment from ongoing daily rebalance turnover average
        one_way_to = 0.5 * gross_traded if step > 0 else 0.0
        tc_usd = equity * gross_traded * tc_rate
        tc_drag_ret = gross_traded * tc_rate

        r_vec = returns.loc[dt].to_numpy(dtype=np.float64)
        gross_port_ret = float(np.dot(target_vec, r_vec))
        net_port_ret = gross_port_ret - tc_drag_ret

        new_equity = equity * (1.0 + net_port_ret)

        # Update drifted end-of-day weights entering t + 1
        denom = 1.0 + gross_port_ret
        if denom > 0.0:
            prev_weights_vec = target_vec * (1.0 + r_vec) / denom
        else:
            prev_weights_vec = np.zeros(n_assets, dtype=np.float64)

        equity = new_equity
        peak_equity = max(peak_equity, equity)

        equity_hist.append(equity)
        daily_ret_hist.append(net_port_ret)
        exposure_hist.append(target_exp * 100.0)
        one_way_turnover_hist.append(one_way_to)
        tc_cost_usd_hist.append(tc_usd)
        gate_hist.append(gate_status)
        regime_hist.append(regime_label)
        max_cluster_hist.append(max(cluster_counts.values()) if cluster_counts else 0)
        last_target_weights = target_w_dict
        last_cluster_counts = cluster_counts

    df_book = pd.DataFrame(
        {
            "equity_usd": equity_hist,
            "daily_ret": daily_ret_hist,
            "exposure_pct": exposure_hist,
            "one_way_turnover": one_way_turnover_hist,
            "tc_cost_usd": tc_cost_usd_hist,
            "gate_status": gate_hist,
            "regime": regime_hist,
            "max_cluster_count": max_cluster_hist,
        },
        index=eval_dates,
    )
    df_book["cum_peak_usd"] = df_book["equity_usd"].cummax().clip(lower=init_cap)
    df_book["drawdown_pct"] = (df_book["equity_usd"] / df_book["cum_peak_usd"] - 1.0) * 100.0

    n_days = len(df_book)
    total_return_pct = (df_book["equity_usd"].iloc[-1] / init_cap - 1.0) * 100.0
    cagr_pct = ((df_book["equity_usd"].iloc[-1] / init_cap) ** (252.0 / n_days) - 1.0) * 100.0
    ann_vol_pct = float(df_book["daily_ret"].std(ddof=1) * np.sqrt(252.0) * 100.0)
    sharpe = (
        float((df_book["daily_ret"].mean() / df_book["daily_ret"].std(ddof=1)) * np.sqrt(252.0))
        if df_book["daily_ret"].std(ddof=1) > 0.0
        else 0.0
    )
    max_dd_pct = float(df_book["drawdown_pct"].min())
    ann_turnover_pct = float(df_book["one_way_turnover"].iloc[1:].mean() * 252.0 * 100.0)
    total_tc_usd = float(df_book["tc_cost_usd"].sum())
    avg_exposure_pct = float(df_book["exposure_pct"].mean())
    cb_trigger_days = int((df_book["gate_status"] != "NORMAL").sum())

    summary = {
        "book": book_name,
        "final_equity_usd": float(df_book["equity_usd"].iloc[-1]),
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr_pct,
        "ann_vol_pct": ann_vol_pct,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_dd_pct,
        "ann_turnover_pct": ann_turnover_pct,
        "total_tc_usd": total_tc_usd,
        "avg_exposure_pct": avg_exposure_pct,
        "max_cluster_observed": int(df_book["max_cluster_count"].max()),
        "risk_gate_days": cb_trigger_days,
    }

    latest_snapshot = {
        "run_date": eval_dates[-1].strftime("%Y-%m-%d"),
        "book": book_name,
        "equity_usd": float(df_book["equity_usd"].iloc[-1]),
        "daily_ret_pct": float(df_book["daily_ret"].iloc[-1] * 100.0),
        "drawdown_pct": float(df_book["drawdown_pct"].iloc[-1]),
        "exposure_pct": float(df_book["exposure_pct"].iloc[-1]),
        "regime": str(df_book["regime"].iloc[-1]),
        "gate_status": str(df_book["gate_status"].iloc[-1]),
        "target_weights": last_target_weights,
        "cluster_counts": last_cluster_counts,
        "prices": prices.loc[eval_dates[-1]].to_dict(),
    }

    return {
        "daily_df": df_book,
        "summary": summary,
        "latest_snapshot": latest_snapshot,
    }


def run_tri_book_ablation(config: dict[str, Any]) -> dict[str, Any]:
    """Run Book A, Book B, and Book C side-by-side on identical 20d momentum signals."""
    assert_paper_only(config)

    universe = generate_synthetic_universe(config)
    prices = universe["prices"]
    returns = universe["returns"]
    benchmark = universe["benchmark"]
    cluster_map = universe["cluster_map"]
    regime_labels = universe["regime_labels"]
    eval_start_idx = int(universe["eval_start_idx"])

    mom_lookback = int(config.get("momentum_lookback_days", 20))
    # Strictly lagged 20-day momentum score (returns up to close t - 1)
    momentum = prices.pct_change(mom_lookback).shift(1)

    regime_df = compute_regime_exposure_series(
        benchmark=benchmark,
        ma_fast=int(config.get("regime_ma_fast", 50)),
        ma_slow=int(config.get("regime_ma_slow", 100)),
        confirm_days=int(config.get("regime_confirm_days", 2)),
        exposures=config.get("regime_exposures"),
    )

    book_a = _simulate_single_book(
        book_name="Book A (Baseline)",
        prices=prices,
        returns=returns,
        momentum=momentum,
        regime_df=regime_df,
        cluster_map=cluster_map,
        eval_start_idx=eval_start_idx,
        config=config,
        use_regime_shield=False,
        use_rank_hold=False,
        use_cluster_cap=False,
        use_circuit_breakers=False,
    )
    book_b = _simulate_single_book(
        book_name="Book B (Regime Shield)",
        prices=prices,
        returns=returns,
        momentum=momentum,
        regime_df=regime_df,
        cluster_map=cluster_map,
        eval_start_idx=eval_start_idx,
        config=config,
        use_regime_shield=True,
        use_rank_hold=False,
        use_cluster_cap=False,
        use_circuit_breakers=False,
    )
    book_c = _simulate_single_book(
        book_name="Book C (Full Risk Guard)",
        prices=prices,
        returns=returns,
        momentum=momentum,
        regime_df=regime_df,
        cluster_map=cluster_map,
        eval_start_idx=eval_start_idx,
        config=config,
        use_regime_shield=True,
        use_rank_hold=True,
        use_cluster_cap=True,
        use_circuit_breakers=True,
    )

    metrics_df = pd.DataFrame([book_a["summary"], book_b["summary"], book_c["summary"]])

    return {
        "books": {
            "Book A (Baseline)": book_a["daily_df"],
            "Book B (Regime Shield)": book_b["daily_df"],
            "Book C (Full Risk Guard)": book_c["daily_df"],
        },
        "metrics_df": metrics_df,
        "latest_book_c_snapshot": book_c["latest_snapshot"],
        "cluster_map": cluster_map,
        "regime_labels": regime_labels.iloc[eval_start_idx:],
    }
