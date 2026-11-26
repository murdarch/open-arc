"""100% synthetic StockQL-shaped SQLite mini-database for CPU-ARC benchmarks.

Zero provider data: every company, price series, split factor, and quarterly
fundamental row is deterministically synthesized to test real financial/SQL edge cases:
  1. Fiscal-vs-Calendar Year divergence (e.g., May-ending or Sept-ending fiscal years).
  2. Split-adjusted vs. unadjusted raw close prices (e.g., 4-for-1 or 10-for-1 splits).
  3. Survivorship bias (active vs. delisted universe aggregates).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Callable


SCHEMA_SQL = """
CREATE TABLE companies (
    ticker TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sector TEXT NOT NULL,
    fiscal_year_end_month INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'delisted')),
    delisted_date TEXT
);

CREATE TABLE quarterly_financials (
    ticker TEXT NOT NULL,
    period_end TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    fiscal_quarter INTEGER NOT NULL,
    calendar_year INTEGER NOT NULL,
    calendar_quarter INTEGER NOT NULL,
    revenue_musd REAL NOT NULL,
    operating_income_musd REAL NOT NULL,
    PRIMARY KEY (ticker, period_end),
    FOREIGN KEY (ticker) REFERENCES companies(ticker)
);

CREATE TABLE daily_prices (
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    raw_close REAL NOT NULL,
    split_factor_cumulative REAL NOT NULL,
    adj_close REAL NOT NULL,
    PRIMARY KEY (ticker, trade_date),
    FOREIGN KEY (ticker) REFERENCES companies(ticker)
);
"""


def build_synthetic_financial_db(db_path: Path | str = ":memory:") -> sqlite3.Connection:
    """Create and populate the deterministic synthetic financial SQLite database."""
    if db_path != ":memory:":
        path_obj = Path(db_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        if path_obj.exists():
            path_obj.unlink()
        conn = sqlite3.connect(str(path_obj))
    else:
        conn = sqlite3.connect(":memory:")

    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)

    companies = [
        # Non-December fiscal year (FY ends May 31 — classic enterprise software trap, e.g. ORCL-like)
        ("KSTL", "Kestrel Systems Corp", "Software", 5, "active", None),
        # Non-December fiscal year (FY ends Sept 30 — hardware/device calendar)
        ("AETH", "Aether Semiconductor Inc", "Semiconductors", 9, "active", None),
        # Standard December fiscal year
        ("BORL", "Boreal Cloud Systems", "Software", 12, "active", None),
        # Delisted software peer (bankrupt/acquired in 2025 — survivorship trap)
        ("VRTX_DELIST", "Vortex Enterprise SaaS", "Software", 12, "delisted", "2025-11-14"),
    ]
    conn.executemany("INSERT INTO companies VALUES (?, ?, ?, ?, ?, ?)", companies)

    # Quarterly financials:
    # For KSTL (FY ends May):
    #   FY2024 = Q1(2023-08-31), Q2(2023-11-30), Q3(2024-02-29), Q4(2024-05-31) -> sum = 1000.0
    #   FY2025 = Q1(2024-08-31), Q2(2024-11-30), Q3(2025-02-28), Q4(2025-05-31) -> sum = 1200.0 (+20.00% FY2025 YoY)
    #   Extra H2 CY2025 quarters (FY2026 Q1/Q2) accelerate sharply:
    #     2025-08-31 (FY2026 Q1, CY2025 Q3) = 420.0
    #     2025-11-30 (FY2026 Q2, CY2025 Q4) = 460.0
    #   So KSTL Calendar Year returns:
    #     CY2024 = 2024-02-29(260) + 2024-05-31(280) + 2024-08-31(280) + 2024-11-30(300) = 1120.0
    #     CY2025 = 2025-02-28(300) + 2025-05-31(320) + 2025-08-31(420) + 2025-11-30(460) = 1500.0 (+33.93% CY2025 YoY!)
    quarterly_rows = [
        # KSTL (May FY end)
        ("KSTL", "2023-08-31", 2024, 1, 2023, 3, 220.0, 55.0),
        ("KSTL", "2023-11-30", 2024, 2, 2023, 4, 240.0, 60.0),
        ("KSTL", "2024-02-29", 2024, 3, 2024, 1, 260.0, 68.0),
        ("KSTL", "2024-05-31", 2024, 4, 2024, 2, 280.0, 74.0),
        ("KSTL", "2024-08-31", 2025, 1, 2024, 3, 280.0, 75.0),
        ("KSTL", "2024-11-30", 2025, 2, 2024, 4, 300.0, 82.0),
        ("KSTL", "2025-02-28", 2025, 3, 2025, 1, 300.0, 84.0),
        ("KSTL", "2025-05-31", 2025, 4, 2025, 2, 320.0, 91.0),
        ("KSTL", "2025-08-31", 2026, 1, 2025, 3, 420.0, 130.0),
        ("KSTL", "2025-11-30", 2026, 2, 2025, 4, 460.0, 148.0),
        # AETH (Sept FY end):
        #   FY2024 sum = 2000.0; FY2025 sum = 2500.0 (+25.00% FY2025 YoY)
        #   CY2024 sum = 2110.0; CY2025 sum = 2780.0 (+31.75% CY2025 YoY)
        ("AETH", "2023-12-31", 2024, 1, 2023, 4, 470.0, 140.0),
        ("AETH", "2024-03-31", 2024, 2, 2024, 1, 490.0, 148.0),
        ("AETH", "2024-06-30", 2024, 3, 2024, 2, 510.0, 155.0),
        ("AETH", "2024-09-30", 2024, 4, 2024, 3, 530.0, 165.0),
        ("AETH", "2024-12-31", 2025, 1, 2024, 4, 580.0, 185.0),
        ("AETH", "2025-03-31", 2025, 2, 2025, 1, 610.0, 198.0),
        ("AETH", "2025-06-30", 2025, 3, 2025, 2, 640.0, 210.0),
        ("AETH", "2025-09-30", 2025, 4, 2025, 3, 670.0, 225.0),
        ("AETH", "2025-12-31", 2026, 1, 2025, 4, 860.0, 310.0),
        # BORL (Dec FY end — FY == CY):
        #   FY2024 = 800.0; FY2025 = 920.0 (+15.00% YoY)
        ("BORL", "2024-03-31", 2024, 1, 2024, 1, 185.0, 30.0),
        ("BORL", "2024-06-30", 2024, 2, 2024, 2, 195.0, 33.0),
        ("BORL", "2024-09-30", 2024, 3, 2024, 3, 205.0, 36.0),
        ("BORL", "2024-12-31", 2024, 4, 2024, 4, 215.0, 40.0),
        ("BORL", "2025-03-31", 2025, 1, 2025, 1, 215.0, 41.0),
        ("BORL", "2025-06-30", 2025, 2, 2025, 2, 225.0, 44.0),
        ("BORL", "2025-09-30", 2025, 3, 2025, 3, 235.0, 47.0),
        ("BORL", "2025-12-31", 2025, 4, 2025, 4, 245.0, 51.0),
        # VRTX_DELIST (Delisted software peer — collapsed in 2025: FY2024=600, FY2025=300, -50.00%)
        ("VRTX_DELIST", "2024-03-31", 2024, 1, 2024, 1, 150.0, 10.0),
        ("VRTX_DELIST", "2024-06-30", 2024, 2, 2024, 2, 150.0, 8.0),
        ("VRTX_DELIST", "2024-09-30", 2024, 3, 2024, 3, 150.0, 5.0),
        ("VRTX_DELIST", "2024-12-31", 2024, 4, 2024, 4, 150.0, 2.0),
        ("VRTX_DELIST", "2025-03-31", 2025, 1, 2025, 1, 110.0, -12.0),
        ("VRTX_DELIST", "2025-06-30", 2025, 2, 2025, 2, 90.0, -18.0),
        ("VRTX_DELIST", "2025-09-30", 2025, 3, 2025, 3, 60.0, -25.0),
        ("VRTX_DELIST", "2025-12-31", 2025, 4, 2025, 4, 40.0, -30.0),
    ]
    conn.executemany("INSERT INTO quarterly_financials VALUES (?, ?, ?, ?, ?, ?, ?, ?)", quarterly_rows)

    # Daily prices with a 4-for-1 split on AETH between 2025-01-02 and 2025-12-31:
    #   Pre-split 2025-01-02: raw_close = 400.00, adj_close = 100.00
    #   Post-split 2025-12-31: raw_close = 135.00, adj_close = 135.00
    #   Split-adjusted return = +35.00%; unadjusted raw price change = -66.25%!
    price_rows = [
        ("KSTL", "2025-01-02", 80.0, 1.0, 80.0),
        ("KSTL", "2025-12-31", 104.0, 1.0, 104.0),
        ("AETH", "2025-01-02", 400.0, 4.0, 100.0),
        ("AETH", "2025-12-31", 135.0, 1.0, 135.0),
        ("BORL", "2025-01-02", 50.0, 1.0, 50.0),
        ("BORL", "2025-12-31", 59.0, 1.0, 59.0),
    ]
    conn.executemany("INSERT INTO daily_prices VALUES (?, ?, ?, ?, ?)", price_rows)
    conn.commit()
    return conn


def make_sql_tool(conn: sqlite3.Connection) -> Callable[..., list[dict[str, Any]]]:
    """Return a read-only SQL query tool suitable for `invoke_tool(ctx, 'sql_query', ...)`."""

    def sql_query(sql: str, params: list[Any] | tuple[Any, ...] | None = None) -> list[dict[str, Any]]:
        normalized = sql.strip().lstrip("(").upper()
        if not (normalized.startswith("SELECT") or normalized.startswith("WITH")):
            raise ValueError(f"Only read-only SELECT/WITH queries are permitted; got: {sql!r}")
        cur = conn.execute(sql, tuple(params or ()))
        return [dict(row) for row in cur.fetchall()]

    return sql_query


SCHEMA_DESCRIPTION = """SQLite database tables:
1. companies(ticker TEXT PRIMARY KEY, name TEXT, sector TEXT, fiscal_year_end_month INTEGER, status TEXT ['active'|'delisted'], delisted_date TEXT)
2. quarterly_financials(ticker TEXT, period_end TEXT, fiscal_year INTEGER, fiscal_quarter INTEGER, calendar_year INTEGER, calendar_quarter INTEGER, revenue_musd REAL, operating_income_musd REAL)
3. daily_prices(ticker TEXT, trade_date TEXT, raw_close REAL, split_factor_cumulative REAL, adj_close REAL)
"""
