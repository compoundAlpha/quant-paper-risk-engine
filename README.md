# quant-paper-risk-engine

A production-style, multi-book automated **paper-trading and portfolio risk-management engine** (`PAPER_ONLY = True` hard-locked) demonstrating institutional portfolio guardrails, tri-book quantitative ablation, and a WAL-mode SQLite shadow execution ledger.

> **Hard Safety Lock & Synthetic Data Notice (`PAPER_ONLY = True` | `SYNTHETIC_DEMO`):** This repository contains zero live alpha signals, zero broker adapters/credentials, and zero personal paths. All market series are generated deterministically by a multi-regime synthetic factor engine.

---

## Architecture Overview

| Component | Path | Responsibility |
| --- | --- | --- |
| **Risk Config** | `config/risk_config.json` | Defines `PAPER_ONLY: true`, `$100,000` starting equity, drawdown circuit breakers, cluster cap (`<= 3`), and `25 bps` transaction costs. |
| **Multi-Book Simulator** | `src/portfolio_simulator.py` | Generates the 40-asset, 8-cluster, 2-year synthetic universe (Bull / Sideways / Crash / Recovery) and runs Book A, Book B, and Book C side-by-side on identical lagged 20d momentum. |
| **WAL Shadow Ledger** | `src/shadow_ledger.py` | WAL-mode SQLite ledger enforcing `PAPER_ONLY = True`, pre-flight `PRAGMA integrity_check`, SHA-256 config manifest verification, idempotent `--once` runs, and Markdown paper tickets. |
| **Ablation Reporter** | `src/generate_report.py` | Produces `reports/risk_ablation_summary.md` and 3 publication-grade 300-DPI PNG charts in `reports/figures/`. |
| **Test Suite** | `tests/test_risk_engine.py` | 13 pytest checks covering `PAPER_ONLY` enforcement, 2-day regime confirmation, rank-hold churn reduction, cluster caps, circuit breakers, WAL idempotency, and end-to-end reporting. |
| **CI Pipeline** | `.github/workflows/ci.yml` | Runs `pytest -q` on Python `3.12` on every push and pull request. |

---

## Institutional Risk Guardrails Explained

All three books share the exact same **strictly lagged 20-day momentum score** and **25 bps** linear transaction-cost model:

1. **Book A (Baseline):** Strict Top-10 equal weight, always `100%` invested. Suffers full crash drawdowns, cluster crowding, and rank-whipsaw churn.
2. **Book B (Regime Shield):** Applies a strictly lagged **MA50 / MA100 Regime Cash Shield** (`100%` Bull / `50%` Sideways / `25%` Crash) gated by a **2-day whipsaw confirmation** filter.
3. **Book C (Full Risk Guard):** Combines the Regime Cash Shield with three additional institutional risk controls:
   - **Rank-Hold Turnover Buffer:** Enter Top-`10`, hold existing names until rank drops below Top-`18`, cutting unnecessary sideways churn.
   - **Correlation Cluster Cap:** Hard cap of at most `3` assets per correlation cluster (`8` clusters across `40` assets) to prevent single-theme blowups.
   - **Drawdown & Circuit-Breaker Hierarchy:**
     - **Daily Hard Stop (`-1.0%`):** Drops equity exposure to `0%` for the next session.
     - **Weekly Circuit Breaker (`-2.0%`):** Halts equity exposure (`0%`) for the remainder of the ISO week until Monday reset.
     - **Rolling 63-Day Drawdown De-leveraging (`-2.5%`):** Scales target exposure by `0.5x` until drawdown recovers.
4. **WAL-Mode SQLite Shadow Ledger (`src/shadow_ledger.py`):**
   - Enforces `PRAGMA journal_mode=WAL` and `PRAGMA integrity_check` prior to every write.
   - Pins `config/risk_config.json` via SHA-256 manifest hashing (`ConfigManifestMismatchError` on unapproved config drift).
   - Ensures daily `--once` execution is strictly **idempotent** (`RECORDED` on first run, `IDEMPOTENT_SKIP` on repeat runs) and exports auditable Markdown paper tickets.

---

## How to Run

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Full Tri-Book Simulation & Generate Report + Charts
```bash
python -m src.generate_report
```
This writes [`reports/risk_ablation_summary.md`](reports/risk_ablation_summary.md), renders the 3 PNG charts under `reports/figures/`, and exercises an idempotent shadow-ledger verification pass.

### 3. Run One Idempotent Shadow-Ledger Ticket Pass (`--once`)
```bash
python -m src.shadow_ledger --once
```
Creates/updates `data/shadow_ledger.sqlite3` (WAL mode) and writes the daily Markdown paper ticket under `data/tickets/`. Re-running `--once` for the same simulation date safely returns `IDEMPOTENT_SKIP` with zero duplicate orders.

### 4. Run Unit & Integration Tests
```bash
pytest -q
```

---

## Generated Audit Charts

| Chart | Summary |
| --- | --- |
| ![Tri-Book Equity and Drawdown Comparison](reports/figures/tri_book_equity_comparison.png) | **Tri-Book Equity & Drawdown Ablation** — Compares Book A, Book B, and Book C equity trajectories and drawdowns across Bull, Sideways, Crash, and Recovery regimes. |
| ![Turnover and Cost Savings](reports/figures/turnover_and_cost_savings.png) | **Turnover & Transaction Cost Savings** — Quantifies annualized one-way turnover reduction and cumulative 25 bps transaction-cost savings from the Rank-Hold Buffer. |
| ![Drawdown and Exposure Timeline](reports/figures/drawdown_and_exposure_timeline.png) | **Dynamic Exposure & Drawdown Protection** — Visualizes Regime Cash Shield steps and circuit-breaker de-risking alongside drawdown compression. |

---

## Disclaimer

This software is provided strictly for educational, research, and quantitative software engineering portfolio demonstration purposes. It operates exclusively in `PAPER_ONLY = True` simulation mode on synthetic data (`SYNTHETIC_DEMO`) and does not constitute financial advice or a live trading system.
