# Multi-Book Portfolio Risk Ablation & Shadow Ledger Summary

> **Execution Lock:** `PAPER_ONLY = True` | **Dataset:** `SYNTHETIC_DEMO` (40 assets across 8 correlation clusters, 504 trading days)  
> **Educational & Portfolio Notice:** All returns, allocations, and paper tickets are simulated synthetically for quantitative risk engineering demonstration only.

---

## 1. Tri-Book Ablation Results (20d Lagged Momentum @ 25 bps TC)

| Book | Final Equity | Total Return | CAGR | Ann Vol | Sharpe | Max Drawdown | Ann Turnover (1W) | TC Drag (25 bps) | Avg Exposure | Max Cluster | Gate Days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Book A (Baseline) | $146,919.91 | +46.92% | +21.21% | 13.24% | 1.52 | -19.42% | 3,794.5% | $52,276.12 | 100.0% | 5 | 0 |
| Book B (Regime Shield) | $128,739.76 | +28.74% | +13.46% | 10.51% | 1.25 | -20.76% | 3,121.3% | $41,296.09 | 76.7% | 5 | 0 |
| Book C (Full Risk Guard) | $134,933.93 | +34.93% | +16.16% | 8.26% | 1.86 | -10.08% | 1,790.3% | $22,652.09 | 61.6% | 3 | 205 |

### Key Ablation Takeaways (`Book C` vs. `Book A`)
- **Max Drawdown Compression:** `-19.42%` -> `-10.08%` (**48.1%** drawdown reduction)
- **One-Way Annualized Turnover Reduction:** `3,794.5%` -> `1,790.3%` (**-52.8%** churn)
- **Cumulative Transaction Cost Savings (25 bps):** `$52,276.12` -> `$22,652.09` (**$29,624.03** saved)
- **Cluster Concentration Bound:** Unconstrained `Book A` reached `5` assets in a single cluster; `Book C` strictly enforced `<= 3` (`3` max observed).

![Tri-Book Equity and Drawdown Comparison](figures/tri_book_equity_comparison.png)

---

## 2. Turnover Reduction & Transaction Cost Savings

`Book C` replaces naive strict Top-10 rebalancing with a **Rank-Hold Turnover Buffer** (enter Top-`10`, hold until rank falls below Top-`18`), cutting unnecessary rank-whipsaw trades during sideways market regimes.

![Turnover and Cost Savings](figures/turnover_and_cost_savings.png)

---

## 3. Dynamic Regime Exposure & Circuit-Breaker Timeline

`Book C` layers **Daily Hard Stop** (`-1.0%`), **Weekly Circuit Breaker** (`-2.0%`), and **Rolling Drawdown De-leveraging** (`-2.5%` -> `0.5x` multiplier) on top of the lagged **MA50/MA100 Regime Cash Shield** (`100%` Bull / `50%` Sideways / `25%` Crash with `2`-day confirmation).

![Drawdown and Exposure Timeline](figures/drawdown_and_exposure_timeline.png)

---

## 4. WAL-Mode SQLite Shadow Ledger & Manifest Audit

| Integrity / Operational Check | Observed Result |
| --- | --- |
| Configuration Source | `config/risk_config.json` |
| Hard `PAPER_ONLY` Lock | `True` |
| Config SHA-256 Manifest | `89df693cca03bf6b...` |
| SQLite Journal Mode | `WAL` |
| SQLite `PRAGMA integrity_check` | `ok` |
| Shadow Ledger Database | `data/shadow_ledger.sqlite3` |
| Latest Recorded Ticket Date | `2025-12-04` |
| Initial `--once` Pass Status | `RECORDED` (`10` paper orders) |
| Repeat `--once` Idempotency Check | `IDEMPOTENT_SKIP` (`0` duplicate orders) |
| Daily Markdown Ticket Artifact | `data/tickets/paper_ticket_2025-12-04.md` |

---

## 5. Limitations & Assumptions

1. **Synthetic Universe:** Returns are produced by a deterministic multi-regime factor simulator (`SYNTHETIC_DEMO`) without real-world corporate actions, borrow fees, or intraday liquidity gaps.
2. **Transaction Cost Model:** Uses a flat `25` bps linear cost per dollar traded (`sum(|w_target - w_drifted|)`) rather than market-impact square-root slippage.
3. **Paper Execution Only:** `PAPER_ONLY = True` is enforced in both module constants and SQLite `CHECK` constraints; no live broker adapters exist in this repository.
