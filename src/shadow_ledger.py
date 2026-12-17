"""WAL-mode SQLite shadow paper-trading ledger with SHA-256 manifest & idempotency."""

from __future__ import annotations

import argparse
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.portfolio_simulator import (
    PAPER_ONLY,
    SYNTHETIC_LABEL,
    PaperOnlyViolationError,
    assert_paper_only,
    load_risk_config,
    run_tri_book_ablation,
)


class ConfigManifestMismatchError(RuntimeError):
    """Raised when the current config SHA-256 diverges from the ledger's recorded manifest."""


class PreflightCheckError(RuntimeError):
    """Raised when pre-flight SQLite or portfolio risk invariant checks fail."""


class ShadowLedger:
    """Idempotent WAL-mode SQLite paper ledger (PAPER_ONLY = True)."""

    def __init__(
        self,
        db_path: Path | str = Path("data/shadow_ledger.sqlite3"),
        config: dict[str, Any] | None = None,
        config_sha256: str = "",
    ) -> None:
        if PAPER_ONLY is not True:
            raise PaperOnlyViolationError("ShadowLedger requires PAPER_ONLY = True.")
        if config is None:
            raise PaperOnlyViolationError("ShadowLedger requires explicit PAPER_ONLY config.")
        assert_paper_only(config)

        if not config_sha256:
            raise ValueError("config_sha256 manifest hash must be non-empty.")

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.config_sha256 = config_sha256

        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def __enter__(self) -> ShadowLedger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        if getattr(self, "conn", None) is not None:
            self.conn.close()
            self.conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")

        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS config_manifests (
                config_sha256 TEXT PRIMARY KEY,
                paper_only INTEGER NOT NULL CHECK (paper_only = 1),
                data_source TEXT NOT NULL,
                created_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ledger_runs (
                run_date TEXT PRIMARY KEY,
                book_name TEXT NOT NULL,
                config_sha256 TEXT NOT NULL,
                equity_usd REAL NOT NULL,
                daily_ret_pct REAL NOT NULL,
                drawdown_pct REAL NOT NULL,
                exposure_pct REAL NOT NULL,
                regime TEXT NOT NULL,
                gate_status TEXT NOT NULL,
                recorded_utc TEXT NOT NULL,
                FOREIGN KEY (config_sha256) REFERENCES config_manifests(config_sha256)
            );

            CREATE TABLE IF NOT EXISTS positions (
                run_date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                cluster TEXT NOT NULL,
                target_weight REAL NOT NULL,
                notional_usd REAL NOT NULL,
                ref_price REAL NOT NULL,
                shares REAL NOT NULL,
                PRIMARY KEY (run_date, symbol),
                FOREIGN KEY (run_date) REFERENCES ledger_runs(run_date)
            );

            CREATE TABLE IF NOT EXISTS paper_orders (
                order_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                cluster TEXT NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
                delta_notional_usd REAL NOT NULL,
                delta_shares REAL NOT NULL,
                ref_price REAL NOT NULL,
                paper_only INTEGER NOT NULL CHECK (paper_only = 1),
                FOREIGN KEY (run_date) REFERENCES ledger_runs(run_date)
            );
            """
        )
        self.conn.commit()

    def run_preflight_checks(
        self,
        target_weights: dict[str, float],
        cluster_map: dict[str, str],
        equity_usd: float,
    ) -> dict[str, Any]:
        """Run PAPER_ONLY, SQLite WAL/integrity, SHA-256 manifest, and weight checks."""
        assert_paper_only(self.config)

        integrity = self.conn.execute("PRAGMA integrity_check;").fetchone()[0]
        if str(integrity).lower() != "ok":
            raise PreflightCheckError(f"SQLite integrity check failed: {integrity}")

        journal_mode = self.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        if str(journal_mode).lower() != "wal":
            raise PreflightCheckError(f"SQLite journal_mode expected 'wal', got '{journal_mode}'")

        if not math.isfinite(equity_usd) or equity_usd <= 0.0:
            raise PreflightCheckError(f"Invalid portfolio equity_usd: {equity_usd}")

        gross_weight = sum(target_weights.values())
        if any(w < 0.0 or not math.isfinite(w) for w in target_weights.values()):
            raise PreflightCheckError("Negative or non-finite target weight detected.")
        if gross_weight > 1.0 + 1e-6:
            raise PreflightCheckError(f"Gross target weight {gross_weight:.4f} exceeds 1.0000.")

        max_cap = int(self.config["max_assets_per_cluster"])
        cluster_counts: dict[str, int] = {}
        for sym, w in target_weights.items():
            if w > 0.0:
                c = cluster_map.get(sym, "UNKNOWN")
                cluster_counts[c] = cluster_counts.get(c, 0) + 1
                if cluster_counts[c] > max_cap:
                    raise PreflightCheckError(
                        f"Cluster cap violated for {c}: {cluster_counts[c]} > {max_cap}"
                    )

        # Verify SHA-256 manifest against previously locked manifest if present
        row = self.conn.execute(
            "SELECT config_sha256 FROM config_manifests ORDER BY created_utc DESC LIMIT 1;"
        ).fetchone()
        if row is not None and row["config_sha256"] != self.config_sha256:
            raise ConfigManifestMismatchError(
                f"Config SHA-256 mismatch: ledger expects {row['config_sha256'][:12]}..., "
                f"got {self.config_sha256[:12]}..."
            )

        return {
            "paper_only": True,
            "integrity": "ok",
            "journal_mode": str(journal_mode).lower(),
            "manifest_sha256": self.config_sha256,
            "gross_weight": gross_weight,
            "max_cluster_count": max(cluster_counts.values()) if cluster_counts else 0,
        }

    def record_daily_run(
        self,
        snapshot: dict[str, Any],
        cluster_map: dict[str, str],
        ticket_dir: Path | str = Path("data/tickets"),
    ) -> dict[str, Any]:
        """Atomically record a daily paper run and export Markdown ticket (idempotent)."""
        run_date = str(snapshot["run_date"])
        equity_usd = float(snapshot["equity_usd"])
        target_weights: dict[str, float] = dict(snapshot["target_weights"])
        prices: dict[str, float] = dict(snapshot["prices"])

        preflight = self.run_preflight_checks(target_weights, cluster_map, equity_usd)

        existing = self.conn.execute(
            "SELECT run_date, config_sha256 FROM ledger_runs WHERE run_date = ?;",
            (run_date,),
        ).fetchone()
        if existing is not None:
            if existing["config_sha256"] != self.config_sha256:
                raise ConfigManifestMismatchError(
                    f"Existing run for {run_date} uses different config SHA-256."
                )
            ticket_path = Path(ticket_dir) / f"paper_ticket_{run_date}.md"
            return {
                "status": "IDEMPOTENT_SKIP",
                "run_date": run_date,
                "orders_generated": 0,
                "preflight": preflight,
                "ticket_path": str(ticket_path),
            }

        # Fetch previous recorded positions (strictly prior to run_date) to compute order deltas
        prev_run = self.conn.execute(
            "SELECT run_date FROM ledger_runs WHERE run_date < ? ORDER BY run_date DESC LIMIT 1;",
            (run_date,),
        ).fetchone()
        prev_notionals: dict[str, float] = {}
        if prev_run is not None:
            rows = self.conn.execute(
                "SELECT symbol, notional_usd FROM positions WHERE run_date = ?;",
                (prev_run["run_date"],),
            ).fetchall()
            prev_notionals = {r["symbol"]: float(r["notional_usd"]) for r in rows}

        now_utc = datetime.now(timezone.utc).isoformat()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO config_manifests (
                    config_sha256, paper_only, data_source, created_utc
                ) VALUES (?, 1, ?, ?);
                """,
                (self.config_sha256, str(self.config.get("data_source", SYNTHETIC_LABEL)), now_utc),
            )
            self.conn.execute(
                """
                INSERT INTO ledger_runs (
                    run_date, book_name, config_sha256, equity_usd,
                    daily_ret_pct, drawdown_pct, exposure_pct,
                    regime, gate_status, recorded_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_date,
                    str(snapshot["book"]),
                    self.config_sha256,
                    equity_usd,
                    float(snapshot["daily_ret_pct"]),
                    float(snapshot["drawdown_pct"]),
                    float(snapshot["exposure_pct"]),
                    str(snapshot["regime"]),
                    str(snapshot["gate_status"]),
                    now_utc,
                ),
            )

            all_symbols = sorted(set(target_weights.keys()) | set(prev_notionals.keys()))
            order_rows: list[dict[str, Any]] = []
            for sym in all_symbols:
                w = float(target_weights.get(sym, 0.0))
                px = float(prices.get(sym, 100.0))
                notional = equity_usd * w
                shares = notional / px if px > 0.0 else 0.0
                cluster = cluster_map.get(sym, "UNKNOWN")

                if w > 0.0:
                    self.conn.execute(
                        """
                        INSERT INTO positions (
                            run_date, symbol, cluster, target_weight,
                            notional_usd, ref_price, shares
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (run_date, sym, cluster, w, notional, px, shares),
                    )

                delta_usd = notional - prev_notionals.get(sym, 0.0)
                if abs(delta_usd) >= 1.0:
                    side = "BUY" if delta_usd > 0.0 else "SELL"
                    delta_shares = abs(delta_usd) / px if px > 0.0 else 0.0
                    self.conn.execute(
                        """
                        INSERT INTO paper_orders (
                            run_date, symbol, cluster, side,
                            delta_notional_usd, delta_shares, ref_price, paper_only
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1);
                        """,
                        (
                            run_date,
                            sym,
                            cluster,
                            side,
                            abs(delta_usd),
                            delta_shares,
                            px,
                        ),
                    )
                    order_rows.append(
                        {
                            "symbol": sym,
                            "cluster": cluster,
                            "side": side,
                            "delta_notional_usd": abs(delta_usd),
                            "delta_shares": delta_shares,
                            "ref_price": px,
                        }
                    )

        ticket_path = self._export_markdown_ticket(
            ticket_dir=Path(ticket_dir),
            snapshot=snapshot,
            cluster_map=cluster_map,
            orders=order_rows,
            preflight=preflight,
        )

        return {
            "status": "RECORDED",
            "run_date": run_date,
            "orders_generated": len(order_rows),
            "preflight": preflight,
            "ticket_path": str(ticket_path),
        }

    def _export_markdown_ticket(
        self,
        ticket_dir: Path,
        snapshot: dict[str, Any],
        cluster_map: dict[str, str],
        orders: list[dict[str, Any]],
        preflight: dict[str, Any],
    ) -> Path:
        ticket_dir.mkdir(parents=True, exist_ok=True)
        run_date = str(snapshot["run_date"])
        ticket_path = ticket_dir / f"paper_ticket_{run_date}.md"

        lines = [
            f"# Paper Trading Execution Ticket — {run_date}",
            "",
            f"> **Safety Lock:** `PAPER_ONLY = True` | **Dataset:** `{SYNTHETIC_LABEL}` | **Book:** `{snapshot['book']}`",
            "",
            "## Pre-Flight & Risk Summary",
            "",
            "| Check / Metric | Value |",
            "| --- | --- |",
            f"| SQLite Journal Mode | `{preflight['journal_mode'].upper()}` |",
            f"| SQLite Integrity | `{preflight['integrity']}` |",
            f"| Config SHA-256 | `{preflight['manifest_sha256'][:16]}...` |",
            f"| Portfolio Equity | `${snapshot['equity_usd']:,.2f}` |",
            f"| Target Equity Exposure | `{snapshot['exposure_pct']:.1f}%` |",
            f"| Confirmed Market Regime | `{snapshot['regime']}` |",
            f"| Risk Gate Status | `{snapshot['gate_status']}` |",
            f"| Max Cluster Count | `{preflight['max_cluster_count']}` (Cap `{self.config['max_assets_per_cluster']}`) |",
            "",
            "## Paper Orders (Simulated Only)",
            "",
        ]

        if orders:
            lines.extend(
                [
                    "| Symbol | Cluster | Side | Notional (USD) | Shares | Ref Price |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for o in orders:
                lines.append(
                    f"| {o['symbol']} | {o['cluster']} | {o['side']} | "
                    f"${o['delta_notional_usd']:,.2f} | {o['delta_shares']:.2f} | "
                    f"${o['ref_price']:.2f} |"
                )
        else:
            lines.append("_No rebalance orders required (0.0% delta or cash hold)._")

        lines.extend(["", "## Target Holdings", ""])
        target_weights: dict[str, float] = dict(snapshot["target_weights"])
        if target_weights:
            lines.extend(
                [
                    "| Symbol | Cluster | Target Weight | Notional (USD) |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for sym, w in sorted(target_weights.items()):
                lines.append(
                    f"| {sym} | {cluster_map.get(sym, 'UNKNOWN')} | "
                    f"{w * 100.0:.2f}% | ${snapshot['equity_usd'] * w:,.2f} |"
                )
        else:
            lines.append("_100% Cash Allocation (0 equity positions)._")

        ticket_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ticket_path


def run_once(
    config_path: Path | str = Path("config/risk_config.json"),
    db_path: Path | str = Path("data/shadow_ledger.sqlite3"),
    ticket_dir: Path | str = Path("data/tickets"),
) -> dict[str, Any]:
    """Execute one idempotent shadow-ledger pass on the latest simulated Book C snapshot."""
    config, sha256_hex = load_risk_config(config_path)
    ablation = run_tri_book_ablation(config)
    snapshot = ablation["latest_book_c_snapshot"]
    cluster_map = ablation["cluster_map"]

    with ShadowLedger(db_path=db_path, config=config, config_sha256=sha256_hex) as ledger:
        result = ledger.record_daily_run(
            snapshot=snapshot,
            cluster_map=cluster_map,
            ticket_dir=ticket_dir,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run WAL-mode SQLite shadow paper-trading ledger (PAPER_ONLY = True)."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Execute one idempotent daily paper-ledger pass and exit.",
    )
    parser.add_argument(
        "--config",
        default="config/risk_config.json",
        help="Path to risk_config.json",
    )
    parser.add_argument(
        "--db",
        default="data/shadow_ledger.sqlite3",
        help="Path to SQLite shadow ledger database",
    )
    parser.add_argument(
        "--ticket-dir",
        default="data/tickets",
        help="Directory for daily Markdown paper tickets",
    )
    args = parser.parse_args()
    if not args.once:
        parser.error("Specify --once to execute a single idempotent paper-ledger run.")

    res = run_once(config_path=args.config, db_path=args.db, ticket_dir=args.ticket_dir)
    print(
        f"ShadowLedger [--once]: status={res['status']} | "
        f"date={res['run_date']} | orders={res['orders_generated']} | "
        f"WAL={res['preflight']['journal_mode']} | PAPER_ONLY={res['preflight']['paper_only']}"
    )


if __name__ == "__main__":
    main()
