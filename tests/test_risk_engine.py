"""Unit and integration tests for quant-paper-risk-engine."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.generate_report import generate_risk_report
from src.portfolio_simulator import (
    PaperOnlyViolationError,
    assert_paper_only,
    compute_regime_exposure_series,
    evaluate_circuit_breakers,
    load_risk_config,
    run_tri_book_ablation,
    select_target_weights,
)
from src.shadow_ledger import (
    ConfigManifestMismatchError,
    ShadowLedger,
    run_once,
)


def _load_default_config() -> tuple[dict, str]:
    return load_risk_config(Path("config/risk_config.json"))


def test_paper_only_lock_enforced_in_config_loader(tmp_path: Path) -> None:
    cfg, _ = _load_default_config()
    bad_cfg = {**cfg, "PAPER_ONLY": False}
    bad_path = tmp_path / "bad_risk_config.json"
    bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")

    with pytest.raises(PaperOnlyViolationError):
        load_risk_config(bad_path)

    with pytest.raises(PaperOnlyViolationError):
        assert_paper_only({"PAPER_ONLY": False})


def test_paper_only_lock_enforced_in_shadow_ledger(tmp_path: Path) -> None:
    cfg, sha = _load_default_config()
    bad_cfg = {**cfg, "PAPER_ONLY": False}
    with pytest.raises(PaperOnlyViolationError):
        ShadowLedger(db_path=tmp_path / "bad.sqlite3", config=bad_cfg, config_sha256=sha)


def test_regime_cash_shield_two_day_whipsaw_confirmation() -> None:
    # Build 105 days rising cleanly so MA50 > MA100 and P > MA50 -> BULL,
    # then a 1-day dip below MA50 (must NOT flip immediately), followed by recovery,
    # then 3 consecutive days below MA50 -> confirmed flip out of BULL.
    prices = list(np.linspace(100.0, 140.0, 105))
    # Day 105: sharp 1-day dip below MA50 (MA50 is ~130, so 120 < MA50, while MA50 > MA100)
    prices.append(120.0)
    # Day 106: bounce back above MA50 -> 1-day dip was a whipsaw, must stay BULL!
    prices.append(142.0)
    # Days 107, 108, 109: sustained drop below MA50 -> flips to SIDEWAYS after 2 days
    prices.extend([120.0, 118.0, 116.0])

    idx = pd.bdate_range("2024-01-01", periods=len(prices))
    bench = pd.Series(prices, index=idx)
    res = compute_regime_exposure_series(bench, ma_fast=50, ma_slow=100, confirm_days=2)

    # Note 1-day lag: close at 105 affects row 106, close at 106 affects row 107
    # Because close 105 is only 1 day below MA50, confirmed_regime at 106 stays BULL
    assert res["raw_regime"].iloc[106] == "SIDEWAYS"
    assert res["confirmed_regime"].iloc[106] == "BULL"
    assert res["base_exposure"].iloc[106] == 1.0

    # After two consecutive lagged SIDEWAYS signals (closes 107 & 108 -> rows 108 & 109), confirms SIDEWAYS
    assert res["confirmed_regime"].iloc[109] == "SIDEWAYS"
    assert res["base_exposure"].iloc[109] == 0.5


def test_rank_hold_buffer_selection_and_turnover_reduction() -> None:
    assets = [f"A{i:02d}" for i in range(1, 26)]
    cluster_map = {a: f"C{i % 8}" for i, a in enumerate(assets)}

    # Day 1: A01..A10 are top 10
    scores_d1 = pd.Series(np.linspace(25.0, 1.0, 25), index=assets)
    w1, _ = select_target_weights(
        scores_d1, prev_holdings=set(), cluster_map=cluster_map, top_n=10, rank_hold_threshold=18
    )
    assert set(w1.keys()) == set(assets[:10])

    # Day 2: A01..A10 slip slightly to ranks 6..15, while A11..A15 move to ranks 1..5
    reordered = assets[10:15] + assets[0:10] + assets[15:]
    scores_d2 = pd.Series(np.linspace(25.0, 1.0, 25), index=reordered)

    w2_strict, _ = select_target_weights(
        scores_d2, prev_holdings=set(w1.keys()), cluster_map=cluster_map, top_n=10, rank_hold_threshold=None
    )
    w2_buffered, _ = select_target_weights(
        scores_d2, prev_holdings=set(w1.keys()), cluster_map=cluster_map, top_n=10, rank_hold_threshold=18
    )

    # Strict Top-10 drops A06..A10 (5 swaps); Rank-Hold keeps all A01..A10 (0 swaps!)
    assert len(set(w2_strict.keys()) - set(w1.keys())) == 5
    assert set(w2_buffered.keys()) == set(w1.keys())


def test_correlation_cluster_cap_unit_and_full_simulation() -> None:
    assets = [f"A{i:02d}" for i in range(1, 16)]
    # First 7 assets all belong to CLUSTER_A
    cluster_map = {a: ("CLUSTER_A" if i < 7 else f"CLUSTER_{chr(66 + (i % 4))}") for i, a in enumerate(assets)}
    scores = pd.Series(np.linspace(15.0, 1.0, 15), index=assets)

    weights, counts = select_target_weights(
        scores,
        prev_holdings=set(),
        cluster_map=cluster_map,
        top_n=10,
        rank_hold_threshold=None,
        max_per_cluster=3,
        target_exposure=1.0,
    )
    assert len(weights) == 10
    assert counts["CLUSTER_A"] == 3
    assert max(counts.values()) <= 3

    cfg, _ = _load_default_config()
    ablation = run_tri_book_ablation(cfg)
    metrics = ablation["metrics_df"].set_index("book")
    assert metrics.loc["Book C (Full Risk Guard)", "max_cluster_observed"] <= cfg["max_assets_per_cluster"]
    assert (
        metrics.loc["Book C (Full Risk Guard)", "ann_turnover_pct"]
        < metrics.loc["Book A (Baseline)", "ann_turnover_pct"]
    )


def test_daily_hard_stop_circuit_breaker() -> None:
    cfg, _ = _load_default_config()
    res = evaluate_circuit_breakers(
        prev_daily_ret_pct=-1.25,
        prev_weekly_ret_pct=-1.25,
        prev_rolling_dd_pct=-1.25,
        in_weekly_halt=False,
        is_new_week=False,
        config=cfg,
    )
    assert res["exposure_scale"] == 0.0
    assert res["weekly_halt"] is False
    assert res["gate_status"] == "DAILY_HARD_STOP"


def test_weekly_circuit_breaker_and_week_reset() -> None:
    cfg, _ = _load_default_config()
    # Trigger weekly breaker at -2.1%
    hit = evaluate_circuit_breakers(
        prev_daily_ret_pct=-0.6,
        prev_weekly_ret_pct=-2.1,
        prev_rolling_dd_pct=-2.1,
        in_weekly_halt=False,
        is_new_week=False,
        config=cfg,
    )
    assert hit["exposure_scale"] == 0.0
    assert hit["weekly_halt"] is True
    assert hit["gate_status"] == "WEEKLY_CIRCUIT_BREAKER"

    # Next day in same week remains halted even if daily return is flat
    same_week = evaluate_circuit_breakers(
        prev_daily_ret_pct=0.0,
        prev_weekly_ret_pct=-2.1,
        prev_rolling_dd_pct=-2.1,
        in_weekly_halt=True,
        is_new_week=False,
        config=cfg,
    )
    assert same_week["exposure_scale"] == 0.0
    assert same_week["gate_status"] == "WEEKLY_HALT_ACTIVE"

    # New week resets weekly halt (assuming rolling DD is recovered above -2.5%)
    new_week = evaluate_circuit_breakers(
        prev_daily_ret_pct=0.2,
        prev_weekly_ret_pct=0.2,
        prev_rolling_dd_pct=-1.0,
        in_weekly_halt=True,
        is_new_week=True,
        config=cfg,
    )
    assert new_week["exposure_scale"] == 1.0
    assert new_week["weekly_halt"] is False
    assert new_week["gate_status"] == "NORMAL"


def test_rolling_drawdown_deleveraging_multiplier() -> None:
    cfg, _ = _load_default_config()
    res = evaluate_circuit_breakers(
        prev_daily_ret_pct=-0.4,
        prev_weekly_ret_pct=-1.2,
        prev_rolling_dd_pct=-3.1,
        in_weekly_halt=False,
        is_new_week=False,
        config=cfg,
    )
    assert res["exposure_scale"] == 0.5
    assert res["gate_status"] == "ROLLING_DD_DELEVERAGE"


def test_shadow_ledger_wal_mode_and_preflight_integrity(tmp_path: Path) -> None:
    cfg, sha = _load_default_config()
    db_path = tmp_path / "ledger.sqlite3"
    ablation = run_tri_book_ablation(cfg)
    snap = ablation["latest_book_c_snapshot"]
    cmap = ablation["cluster_map"]

    with ShadowLedger(db_path=db_path, config=cfg, config_sha256=sha) as ledger:
        res = ledger.record_daily_run(snap, cmap, ticket_dir=tmp_path / "tickets")
        assert res["status"] == "RECORDED"
        assert res["preflight"]["journal_mode"] == "wal"
        assert res["preflight"]["integrity"] == "ok"
        assert res["preflight"]["paper_only"] is True

    # Confirm WAL mode persists on fresh read connection
    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"
    finally:
        conn.close()


def test_shadow_ledger_idempotent_daily_runs(tmp_path: Path) -> None:
    cfg, sha = _load_default_config()
    db_path = tmp_path / "ledger.sqlite3"
    ticket_dir = tmp_path / "tickets"

    res1 = run_once(db_path=db_path, ticket_dir=ticket_dir)
    res2 = run_once(db_path=db_path, ticket_dir=ticket_dir)

    assert res1["status"] == "RECORDED"
    assert res2["status"] == "IDEMPOTENT_SKIP"
    assert res2["orders_generated"] == 0

    conn = sqlite3.connect(db_path)
    try:
        run_cnt = conn.execute("SELECT COUNT(*) FROM ledger_runs;").fetchone()[0]
        ord_cnt = conn.execute("SELECT COUNT(*) FROM paper_orders;").fetchone()[0]
        assert run_cnt == 1
        assert ord_cnt == res1["orders_generated"]
    finally:
        conn.close()


def test_shadow_ledger_sha256_manifest_mismatch_rejected(tmp_path: Path) -> None:
    cfg, sha = _load_default_config()
    db_path = tmp_path / "ledger.sqlite3"
    ablation = run_tri_book_ablation(cfg)
    snap = ablation["latest_book_c_snapshot"]
    cmap = ablation["cluster_map"]

    with ShadowLedger(db_path=db_path, config=cfg, config_sha256=sha) as ledger:
        ledger.record_daily_run(snap, cmap, ticket_dir=tmp_path / "tickets")

    tampered_cfg = {**cfg, "daily_hard_stop_pct": -5.0}
    tampered_sha = "f" * 64
    with ShadowLedger(db_path=db_path, config=tampered_cfg, config_sha256=tampered_sha) as ledger2:
        with pytest.raises(ConfigManifestMismatchError):
            ledger2.record_daily_run(snap, cmap, ticket_dir=tmp_path / "tickets")


def test_daily_markdown_ticket_export_public_safe(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite3"
    ticket_dir = tmp_path / "tickets"
    res = run_once(db_path=db_path, ticket_dir=ticket_dir)
    ticket_path = Path(res["ticket_path"])
    assert ticket_path.exists()
    text = ticket_path.read_text(encoding="utf-8")
    assert "PAPER_ONLY = True" in text
    assert "SYNTHETIC_DEMO" in text
    assert "C:\\Users" not in text
    assert (os.environ.get("USER") or os.environ.get("USERNAME") or "") not in text


def test_end_to_end_report_and_charts_generation(tmp_path: Path) -> None:
    out = generate_risk_report(
        config_path=Path("config/risk_config.json"),
        db_path=tmp_path / "data" / "shadow_ledger.sqlite3",
        ticket_dir=tmp_path / "data" / "tickets",
        report_path=tmp_path / "reports" / "risk_ablation_summary.md",
        figures_dir=tmp_path / "reports" / "figures",
    )
    assert out["first_ledger_run"]["status"] == "RECORDED"
    assert out["second_ledger_run"]["status"] == "IDEMPOTENT_SKIP"

    rep_path = Path(out["report_path"])
    assert rep_path.exists()
    rep_text = rep_path.read_text(encoding="utf-8")
    assert "PAPER_ONLY = True" in rep_text
    assert "figures/tri_book_equity_comparison.png" in rep_text
    assert "figures/turnover_and_cost_savings.png" in rep_text
    assert "figures/drawdown_and_exposure_timeline.png" in rep_text
    assert "C:\\Users" not in rep_text
    assert "/Users/" not in rep_text
    assert (os.environ.get("USER") or os.environ.get("USERNAME") or "") not in rep_text

    for fig_p in out["figures"]:
        p = Path(fig_p)
        assert p.exists()
        assert p.stat().st_size > 10_000
