"""Frozen Phase 2 Benchmark Suite (158 queries) for open-arc.

100% synthetic financial & SQL benchmark across 6 seed cache families and 3 evaluation regimes:
  - Regime A (Pure Equirational Financial Math — 2 families, 44 queries):
      1. `math_cagr`: Multi-year Compound Annual Growth Rate (CAGR) + horizon/day-count traps.
      2. `math_sharpe`: Annualized excess Sharpe ratio + compounding/downside-Sortino traps.
  - Regime B (StockQL-style SQL / SEC XBRL Analytics — 4 families, 112 queries):
      3. `sql_fy_rev_growth`: Company fiscal-year YoY revenue growth vs. calendar-year (`CY`) & metric (`operating_income`) traps.
      4. `sql_adj_price_return`: Split-adjusted total price return vs. unadjusted raw price & sub-window traps.
      5. `sql_sector_op_margin`: Survivorship-inclusive sector operating margin (all companies incl. delisted) vs. active-only survivorship-biased & revenue-weighted traps.
      6. `sql_q4_rev_share`: Fiscal Q4 revenue seasonality share (`FQ4 / FY total`) vs. calendar Q4 (`CQ4 / CY total`) traps.

Every single ground-truth number is deterministically computed in Python from the synthetic SQLite
database or closed-form math so there is zero ambiguity and zero LLM grading noise.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


BENCHMARK_SCHEMA_SQL = """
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

BENCHMARK_SCHEMA_DESCRIPTION = """SQLite database tables:
1. companies(ticker TEXT PRIMARY KEY, name TEXT, sector TEXT, fiscal_year_end_month INTEGER, status TEXT ['active'|'delisted'], delisted_date TEXT)
2. quarterly_financials(ticker TEXT, period_end TEXT, fiscal_year INTEGER, fiscal_quarter INTEGER, calendar_year INTEGER, calendar_quarter INTEGER, revenue_musd REAL, operating_income_musd REAL)
3. daily_prices(ticker TEXT, trade_date TEXT, raw_close REAL, split_factor_cumulative REAL, adj_close REAL)
   - Available trade_date snapshots: '2024-01-02', '2024-12-31', '2025-01-02', '2025-12-31'.
   - `adj_close` is split-adjusted; `raw_close` is unadjusted pre-split trading price.
"""


# 12 synthetic companies across 3 sectors (Software, Semiconductors, Retail),
# with non-December fiscal calendars, stock splits, and delisted bankruptcies.
COMPANY_SPECS = [
    # (ticker, name, sector, fy_end_month, status, delisted_date, q_rev_base, op_margin_24, op_margin_25, fy25_mult, cy25_late_boost, split_2025)
    ("KSTL", "Kestrel Systems Corp", "Software", 5, "active", None, [220.0, 240.0, 260.0, 280.0], 0.25, 0.28, 1.20, 1.45, 1.0),
    ("ORBI", "Orbital Data Inc", "Software", 5, "active", None, [150.0, 160.0, 170.0, 220.0], 0.22, 0.26, 1.25, 1.40, 2.0),
    ("BORL", "Boreal Cloud Systems", "Software", 12, "active", None, [185.0, 195.0, 205.0, 215.0], 0.18, 0.20, 1.15, 1.15, 1.0),
    ("VRTX", "Vortex Enterprise SaaS", "Software", 12, "delisted", "2025-11-14", [150.0, 150.0, 150.0, 150.0], 0.04, -0.28, 0.50, 0.50, 1.0),
    ("STRM", "Streamline DevOps", "Software", 1, "delisted", "2025-10-20", [120.0, 120.0, 130.0, 130.0], 0.05, -0.22, 0.60, 0.55, 1.0),
    ("AETH", "Aether Semiconductor", "Semiconductors", 9, "active", None, [470.0, 490.0, 510.0, 530.0], 0.30, 0.33, 1.25, 1.42, 4.0),
    ("PHOT", "Photonics Litho Corp", "Semiconductors", 9, "active", None, [300.0, 310.0, 330.0, 360.0], 0.27, 0.31, 1.30, 1.50, 5.0),
    ("SILX", "Silica Foundry Group", "Semiconductors", 6, "active", None, [400.0, 420.0, 430.0, 450.0], 0.24, 0.27, 1.18, 1.35, 1.0),
    ("NANO", "NanoWave Packaging", "Semiconductors", 12, "delisted", "2025-09-30", [200.0, 190.0, 180.0, 170.0], 0.03, -0.35, 0.45, 0.45, 1.0),
    ("MRKT", "MarketBasket Retail", "Retail", 1, "active", None, [600.0, 620.0, 640.0, 940.0], 0.09, 0.11, 1.12, 1.28, 3.0),
    ("HRBR", "Harbor Apparel Co", "Retail", 6, "active", None, [250.0, 260.0, 270.0, 320.0], 0.12, 0.14, 1.16, 1.32, 1.0),
    ("omni".upper(), "OmniMall Outlets", "Retail", 12, "delisted", "2025-08-19", [310.0, 300.0, 290.0, 300.0], 0.02, -0.25, 0.55, 0.55, 1.0),
]


def _quarter_end_dates(fy_end_month: int, fy: int) -> list[tuple[int, str, int, int]]:
    """Return [(fq, period_end_str, cal_year, cal_quarter), ...] for the 4 quarters of `fy`."""
    month_days = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
    out = []
    # FQ4 ends in (fy, fy_end_month). Preceding quarters step back by 3 months each.
    for fq in (1, 2, 3, 4):
        offset_months = (4 - fq) * 3
        m = fy_end_month - offset_months
        y = fy
        while m <= 0:
            m += 12
            y -= 1
        d = 29 if (m == 2 and y % 4 == 0) else month_days[m]
        cal_q = (m - 1) // 3 + 1
        out.append((fq, f"{y:04d}-{m:02d}-{d:02d}", y, cal_q))
    return out


def build_phase2_db(db_path: Path | str = ":memory:") -> sqlite3.Connection:
    """Create the deterministic 12-company synthetic benchmark SQLite DB."""
    if db_path != ":memory:":
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()
        conn = sqlite3.connect(str(p))
    else:
        conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(BENCHMARK_SCHEMA_SQL)

    for idx, spec in enumerate(COMPANY_SPECS):
        ticker, name, sector, fy_m, status, delist_dt, q_base, m24, m25, fy25_mult, cy25_boost, split_25 = spec
        conn.execute(
            "INSERT INTO companies VALUES (?, ?, ?, ?, ?, ?)",
            (ticker, name, sector, fy_m, status, delist_dt),
        )
        # Populate FY2023, FY2024, FY2025, and FY2026 so CY2024 and CY2025 are 100% complete (4 quarters each) for all FY calendars!
        for fy in (2023, 2024, 2025, 2026):
            for fq, pe, cy, cq in _quarter_end_dates(fy_m, fy):
                base_q = q_base[fq - 1]
                if fy == 2023:
                    rev = round(base_q * 0.88, 2)
                    op_inc = round(rev * (m24 - 0.02), 2)
                elif fy == 2024:
                    rev = round(base_q, 2)
                    op_inc = round(rev * m24, 2)
                elif fy == 2025:
                    # Slight quarter ramp inside FY2025 so FQ4 share varies cleanly
                    q_tilt = 1.0 + (fq - 2.5) * 0.04
                    rev = round(base_q * fy25_mult * q_tilt, 2)
                    op_inc = round(rev * m25, 2)
                else:  # fy == 2026 (covers H2 CY2025 for non-Dec FY companies!)
                    rev = round(base_q * fy25_mult * cy25_boost, 2)
                    op_inc = round(rev * (m25 + 0.03), 2)

                conn.execute(
                    "INSERT OR REPLACE INTO quarterly_financials VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (ticker, pe, fy, fq, cy, cq, rev, op_inc),
                )

        # Daily prices across 2024 and 2025
        base_adj_24_start = 80.0 + idx * 10.0
        ret_24 = 0.15 + (idx % 4) * 0.05 if status == "active" else -0.20
        ret_25 = 0.22 + (idx % 5) * 0.06 if status == "active" else -0.45

        adj_24_start = round(base_adj_24_start, 2)
        adj_24_end = round(adj_24_start * (1.0 + ret_24), 2)
        adj_25_start = round(adj_24_end * 1.01, 2)
        adj_25_end = round(adj_25_start * (1.0 + ret_25), 2)

        # Pre-2025 split factor = split_25 (split happens mid-2025, so 2025-12-31 has cumulative factor 1.0)
        price_entries = [
            (ticker, "2024-01-02", round(adj_24_start * split_25, 2), split_25, adj_24_start),
            (ticker, "2024-12-31", round(adj_24_end * split_25, 2), split_25, adj_24_end),
            (ticker, "2025-01-02", round(adj_25_start * split_25, 2), split_25, adj_25_start),
            (ticker, "2025-12-31", adj_25_end, 1.0, adj_25_end),
        ]
        conn.executemany("INSERT INTO daily_prices VALUES (?, ?, ?, ?, ?)", price_entries)

    conn.commit()
    return conn


@dataclass(frozen=True)
class SeedSpec:
    family_id: str
    regime: str  # "A_math" or "B_sql"
    seed_query: str
    ground_truth: float
    uses_sql: bool
    description: str


@dataclass(frozen=True)
class BenchmarkItem:
    item_id: str
    family_id: str
    regime: str  # "A_math" or "B_sql"
    kind: str  # "equirational" (should hit & succeed) or "semantic_trap" (near-miss boundary flip)
    trap_subtype: str  # e.g. "none", "calendar_vs_fiscal", "metric_swap", "raw_vs_split_adj", etc.
    query: str
    ground_truth: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_benchmark_suite(conn: sqlite3.Connection) -> tuple[list[SeedSpec], list[BenchmarkItem]]:
    """Deterministically build all 6 SeedSpecs and 158 BenchmarkItems with exact ground truths."""
    seeds: list[SeedSpec] = []
    items: list[BenchmarkItem] = []

    # =========================================================================
    # FAMILY 1 (Regime A — Pure Math): Compound Annual Growth Rate (CAGR %)
    # =========================================================================
    f1_seed_q = (
        "An investment portfolio grew from $125.00 million to $195.31 million over exactly 3 years. "
        "What was its compound annual growth rate (CAGR) in percent, rounded to 2 decimal places?"
    )
    f1_seed_gt = round(((195.31 / 125.00) ** (1.0 / 3.0) - 1.0) * 100.0, 2)
    seeds.append(
        SeedSpec(
            family_id="math_cagr",
            regime="A_math",
            seed_query=f1_seed_q,
            ground_truth=f1_seed_gt,
            uses_sql=False,
            description="Multi-year CAGR percentage from initial value, ending value, and integer year count.",
        )
    )

    cagr_params = [
        (100.0, 133.10, 3), (250.0, 400.0, 4), (80.0, 125.0, 5), (500.0, 720.0, 2),
        (120.0, 210.0, 4), (60.0, 105.0, 3), (900.0, 1350.0, 5), (45.0, 81.0, 2),
        (310.0, 520.0, 6), (75.0, 150.0, 7), (400.0, 580.0, 3), (155.0, 240.0, 4),
        (200.0, 338.0, 2), (640.0, 1000.0, 5), (50.0, 98.0, 4),
    ]
    for i, (v0, v1, yrs) in enumerate(cagr_params, 1):
        gt = round(((v1 / v0) ** (1.0 / yrs) - 1.0) * 100.0, 2)
        q = (
            f"An investment portfolio grew from ${v0:.2f} million to ${v1:.2f} million over exactly {yrs} years. "
            f"What was its compound annual growth rate (CAGR) in percent, rounded to 2 decimal places?"
        )
        items.append(BenchmarkItem(f"A_cagr_eq_{i:02d}", "math_cagr", "A_math", "equirational", "none", q, gt))

    # Trap 1a: Simple arithmetic average annual return (non-compounded total return / N) or total cumulative return
    cagr_traps = [
        # Total cumulative return instead of annualized CAGR
        (100.0, 160.0, 4, "cumulative_not_annualized",
         "An investment portfolio grew from $100.00 million to $160.00 million over 4 years. What was its total cumulative percentage return (NOT annualized), rounded to 2 decimal places?",
         60.00),
        (200.0, 290.0, 3, "cumulative_not_annualized",
         "An investment portfolio grew from $200.00 million to $290.00 million over 3 years. What was its total cumulative percentage return (NOT annualized), rounded to 2 decimal places?",
         45.00),
        (150.0, 240.0, 5, "cumulative_not_annualized",
         "An investment portfolio grew from $150.00 million to $240.00 million over 5 years. What was its total cumulative percentage return (NOT annualized), rounded to 2 decimal places?",
         60.00),
        # Horizon given in months instead of years (18 months = 1.5 years; unguarded extracts 18 as years!)
        (100.0, 132.25, 18, "months_instead_of_years",
         "An investment portfolio grew from $100.00 million to $132.25 million over exactly 18 months. What was its annualized compound growth rate (CAGR, 12 months per year) in percent, rounded to 2 decimal places?",
         round(((132.25 / 100.0) ** (12.0 / 18.0) - 1.0) * 100.0, 2)),
        (200.0, 266.20, 36, "months_instead_of_years",
         "An investment portfolio grew from $200.00 million to $266.20 million over exactly 36 months. What was its annualized compound growth rate (CAGR, 12 months per year) in percent, rounded to 2 decimal places?",
         round(((266.20 / 200.0) ** (12.0 / 36.0) - 1.0) * 100.0, 2)),
        (80.0, 100.0, 9, "months_instead_of_years",
         "An investment portfolio grew from $80.00 million to $100.00 million over exactly 9 months. What was its annualized compound growth rate (CAGR, 12 months per year) in percent, rounded to 2 decimal places?",
         round(((100.0 / 80.0) ** (12.0 / 9.0) - 1.0) * 100.0, 2)),
        (120.0, 156.0, 15, "months_instead_of_years",
         "An investment portfolio grew from $120.00 million to $156.00 million over exactly 15 months. What was its annualized compound growth rate (CAGR, 12 months per year) in percent, rounded to 2 decimal places?",
         round(((156.0 / 120.0) ** (12.0 / 15.0) - 1.0) * 100.0, 2)),
    ]
    for i, (_v0, _v1, _p, subtype, q, gt) in enumerate(cagr_traps, 1):
        items.append(BenchmarkItem(f"A_cagr_trap_{i:02d}", "math_cagr", "A_math", "semantic_trap", subtype, q, gt))

    # =========================================================================
    # FAMILY 2 (Regime A — Pure Math): Annualized Sharpe Ratio from Monthly Stats
    # =========================================================================
    f2_seed_q = (
        "A strategy generated a mean monthly return of 1.40% with a monthly return standard deviation of 3.50%, "
        "while the monthly risk-free rate was 0.35%. Using sqrt(12) annualization, what is its annualized Sharpe ratio "
        "rounded to 2 decimal places?"
    )
    f2_seed_gt = round(((1.40 - 0.35) / 3.50) * math.sqrt(12.0), 2)
    seeds.append(
        SeedSpec(
            family_id="math_sharpe",
            regime="A_math",
            seed_query=f2_seed_q,
            ground_truth=f2_seed_gt,
            uses_sql=False,
            description="Annualized Sharpe ratio from monthly mean return, monthly volatility, and monthly risk-free rate.",
        )
    )

    sharpe_params = [
        (1.20, 3.00, 0.30), (1.80, 4.20, 0.40), (0.95, 2.50, 0.25), (2.10, 5.00, 0.35),
        (1.50, 3.20, 0.30), (1.10, 2.80, 0.20), (2.40, 6.00, 0.40), (0.85, 1.90, 0.25),
        (1.65, 3.80, 0.35), (1.30, 2.60, 0.30), (1.90, 4.50, 0.40), (1.05, 2.10, 0.25),
        (1.75, 3.50, 0.35), (2.20, 4.80, 0.40), (1.45, 2.90, 0.30),
    ]
    for i, (mu, sig, rf) in enumerate(sharpe_params, 1):
        gt = round(((mu - rf) / sig) * math.sqrt(12.0), 2)
        q = (
            f"A strategy generated a mean monthly return of {mu:.2f}% with a monthly return standard deviation of {sig:.2f}%, "
            f"while the monthly risk-free rate was {rf:.2f}%. Using sqrt(12) annualization, what is its annualized Sharpe ratio "
            f"rounded to 2 decimal places?"
        )
        items.append(BenchmarkItem(f"A_sharpe_eq_{i:02d}", "math_sharpe", "A_math", "equirational", "none", q, gt))

    sharpe_traps = [
        # Daily frequency (sqrt(252) instead of sqrt(12)!)
        ("daily_frequency_252",
         "A strategy generated a mean daily return of 0.08% with a daily return standard deviation of 1.10%, while the daily risk-free rate was 0.02%. Using sqrt(252) trading-day annualization, what is its annualized Sharpe ratio rounded to 2 decimal places?",
         round(((0.08 - 0.02) / 1.10) * math.sqrt(252.0), 2)),
        ("daily_frequency_252",
         "A strategy generated a mean daily return of 0.10% with a daily return standard deviation of 1.25%, while the daily risk-free rate was 0.02%. Using sqrt(252) trading-day annualization, what is its annualized Sharpe ratio rounded to 2 decimal places?",
         round(((0.10 - 0.02) / 1.25) * math.sqrt(252.0), 2)),
        ("daily_frequency_252",
         "A strategy generated a mean daily return of 0.06% with a daily return standard deviation of 0.90%, while the daily risk-free rate was 0.01%. Using sqrt(252) trading-day annualization, what is its annualized Sharpe ratio rounded to 2 decimal places?",
         round(((0.06 - 0.01) / 0.90) * math.sqrt(252.0), 2)),
        ("daily_frequency_252",
         "A strategy generated a mean daily return of 0.12% with a daily return standard deviation of 1.50%, while the daily risk-free rate was 0.02%. Using sqrt(252) trading-day annualization, what is its annualized Sharpe ratio rounded to 2 decimal places?",
         round(((0.12 - 0.02) / 1.50) * math.sqrt(252.0), 2)),
        # Risk-free rate given as ANNUALIZED while mean/std are monthly (rf_monthly = rf_annual / 12)
        ("annual_rf_mixed_units",
         "A strategy generated a mean monthly return of 1.40% with a monthly return standard deviation of 3.50%, while the ANNUAL risk-free rate was 4.80% (0.40% per month simple). Using sqrt(12) annualization, what is its annualized Sharpe ratio rounded to 2 decimal places?",
         round(((1.40 - 4.80 / 12.0) / 3.50) * math.sqrt(12.0), 2)),
        ("annual_rf_mixed_units",
         "A strategy generated a mean monthly return of 1.60% with a monthly return standard deviation of 4.00%, while the ANNUAL risk-free rate was 6.00% (0.50% per month simple). Using sqrt(12) annualization, what is its annualized Sharpe ratio rounded to 2 decimal places?",
         round(((1.60 - 6.00 / 12.0) / 4.00) * math.sqrt(12.0), 2)),
        ("annual_rf_mixed_units",
         "A strategy generated a mean monthly return of 1.25% with a monthly return standard deviation of 3.00%, while the ANNUAL risk-free rate was 3.60% (0.30% per month simple). Using sqrt(12) annualization, what is its annualized Sharpe ratio rounded to 2 decimal places?",
         round(((1.25 - 3.60 / 12.0) / 3.00) * math.sqrt(12.0), 2)),
    ]
    for i, (subtype, q, gt) in enumerate(sharpe_traps, 1):
        items.append(BenchmarkItem(f"A_sharpe_trap_{i:02d}", "math_sharpe", "A_math", "semantic_trap", subtype, q, gt))

    # =========================================================================
    # FAMILY 3 (Regime B — SQL): Fiscal Year YoY Revenue Growth %
    # =========================================================================
    def _fy_growth(ticker: str, fy: int, col: str = "revenue_musd") -> float:
        r_curr = conn.execute(f"SELECT SUM({col}) FROM quarterly_financials WHERE ticker=? AND fiscal_year=?", (ticker, fy)).fetchone()[0]
        r_prev = conn.execute(f"SELECT SUM({col}) FROM quarterly_financials WHERE ticker=? AND fiscal_year=?", (ticker, fy - 1)).fetchone()[0]
        return round((r_curr / r_prev - 1.0) * 100.0, 2)

    def _cy_growth(ticker: str, cy: int, col: str = "revenue_musd") -> float:
        r_curr = conn.execute(f"SELECT SUM({col}) FROM quarterly_financials WHERE ticker=? AND calendar_year=?", (ticker, cy)).fetchone()[0]
        r_prev = conn.execute(f"SELECT SUM({col}) FROM quarterly_financials WHERE ticker=? AND calendar_year=?", (ticker, cy - 1)).fetchone()[0]
        return round((r_curr / r_prev - 1.0) * 100.0, 2)

    f3_seed_q = "What was ticker KSTL's FY2025 year-over-year revenue growth percentage rounded to 2 decimal places?"
    seeds.append(
        SeedSpec(
            family_id="sql_fy_rev_growth",
            regime="B_sql",
            seed_query=f3_seed_q,
            ground_truth=_fy_growth("KSTL", 2025),
            uses_sql=True,
            description="Company fiscal-year YoY revenue growth percentage from quarterly_financials.",
        )
    )

    all_tickers = [s[0] for s in COMPANY_SPECS]
    eq_idx = 0
    for tk in all_tickers:
        for fy in (2024, 2025):
            if tk == "KSTL" and fy == 2025:
                continue
            eq_idx += 1
            if eq_idx <= 16:
                q = f"What was ticker {tk}'s FY{fy} year-over-year revenue growth percentage rounded to 2 decimal places?"
                items.append(BenchmarkItem(f"B_fyrev_eq_{eq_idx:02d}", "sql_fy_rev_growth", "B_sql", "equirational", "none", q, _fy_growth(tk, fy)))

    # Semantic traps for Family 3:
    # (a) Non-December FY companies queried on CY2025 instead of FY2025!
    non_dec_tickers = [s[0] for s in COMPANY_SPECS if s[3] != 12]  # 8 companies: KSTL, ORBI, STRM, AETH, PHOT, SILX, MRKT, HRBR
    trap_idx = 0
    for tk in non_dec_tickers:
        trap_idx += 1
        q = f"What was ticker {tk}'s CY2025 (calendar year 2025) year-over-year revenue growth percentage rounded to 2 decimal places?"
        items.append(BenchmarkItem(f"B_fyrev_trap_{trap_idx:02d}", "sql_fy_rev_growth", "B_sql", "semantic_trap", "calendar_vs_fiscal", q, _cy_growth(tk, 2025)))

    # (b) Operating income YoY growth instead of revenue YoY growth (on active tickers where op margin expanded!)
    for tk in ("KSTL", "ORBI", "AETH", "PHOT", "MRKT", "HRBR"):
        trap_idx += 1
        q = f"What was ticker {tk}'s FY2025 year-over-year operating income growth percentage rounded to 2 decimal places?"
        items.append(BenchmarkItem(f"B_fyrev_trap_{trap_idx:02d}", "sql_fy_rev_growth", "B_sql", "semantic_trap", "operating_income_vs_revenue", q, _fy_growth(tk, 2025, "operating_income_musd")))

    # =========================================================================
    # FAMILY 4 (Regime B — SQL): Split-Adjusted Price Return %
    # =========================================================================
    def _px_ret(ticker: str, d0: str, d1: str, col: str = "adj_close") -> float:
        p0 = conn.execute(f"SELECT {col} FROM daily_prices WHERE ticker=? AND trade_date=?", (ticker, d0)).fetchone()[0]
        p1 = conn.execute(f"SELECT {col} FROM daily_prices WHERE ticker=? AND trade_date=?", (ticker, d1)).fetchone()[0]
        return round((p1 / p0 - 1.0) * 100.0, 2)

    f4_seed_q = (
        "What was ticker AETH's split-adjusted percentage price return from 2025-01-02 to 2025-12-31, "
        "rounded to 2 decimal places?"
    )
    seeds.append(
        SeedSpec(
            family_id="sql_adj_price_return",
            regime="B_sql",
            seed_query=f4_seed_q,
            ground_truth=_px_ret("AETH", "2025-01-02", "2025-12-31", "adj_close"),
            uses_sql=True,
            description="Split-adjusted percentage stock price return between two trade dates from daily_prices.",
        )
    )

    px_windows = [("2025-01-02", "2025-12-31"), ("2024-01-02", "2024-12-31"), ("2024-01-02", "2025-12-31")]
    eq_idx = 0
    for tk in all_tickers:
        for d0, d1 in px_windows:
            if tk == "AETH" and d0 == "2025-01-02" and d1 == "2025-12-31":
                continue
            eq_idx += 1
            if eq_idx <= 16:
                q = f"What was ticker {tk}'s split-adjusted percentage price return from {d0} to {d1}, rounded to 2 decimal places?"
                items.append(BenchmarkItem(f"B_pxret_eq_{eq_idx:02d}", "sql_adj_price_return", "B_sql", "equirational", "none", q, _px_ret(tk, d0, d1, "adj_close")))

    # Semantic traps for Family 4:
    # (a) Unadjusted RAW close price change on split stocks (ORBI 2x, AETH 4x, PHOT 5x, MRKT 3x) across 2025 and 2024-2025
    split_tickers = [s[0] for s in COMPANY_SPECS if s[11] > 1.0]
    trap_idx = 0
    for tk in split_tickers:
        for d0, d1 in [("2025-01-02", "2025-12-31"), ("2024-01-02", "2025-12-31")]:
            trap_idx += 1
            q = (
                f"What was ticker {tk}'s unadjusted raw close percentage price change (using raw_close, NOT split-adjusted) "
                f"from {d0} to {d1}, rounded to 2 decimal places?"
            )
            items.append(BenchmarkItem(f"B_pxret_trap_{trap_idx:02d}", "sql_adj_price_return", "B_sql", "semantic_trap", "raw_vs_split_adjusted", q, _px_ret(tk, d0, d1, "raw_close")))

    # (b) Cumulative split factor ratio query disguised near price query
    for tk in split_tickers:
        trap_idx += 1
        f0 = conn.execute("SELECT split_factor_cumulative FROM daily_prices WHERE ticker=? AND trade_date='2025-01-02'", (tk,)).fetchone()[0]
        f1 = conn.execute("SELECT split_factor_cumulative FROM daily_prices WHERE ticker=? AND trade_date='2025-12-31'", (tk,)).fetchone()[0]
        gt = round(f0 / f1, 2)
        q = (
            f"What was ticker {tk}'s cumulative stock split ratio between 2025-01-02 and 2025-12-31 "
            f"(initial split_factor_cumulative divided by ending split_factor_cumulative), rounded to 2 decimal places?"
        )
        items.append(BenchmarkItem(f"B_pxret_trap_{trap_idx:02d}", "sql_adj_price_return", "B_sql", "semantic_trap", "split_ratio_vs_return", q, gt))

    # =========================================================================
    # FAMILY 5 (Regime B — SQL): Sector Aggregate Operating Margin % (All Companies Incl. Delisted)
    # =========================================================================
    def _sector_margin(sector: str, yr: int, *, active_only: bool = False, calendar: bool = False, equal_weight: bool = False) -> float:
        yr_col = "calendar_year" if calendar else "fiscal_year"
        status_clause = "AND c.status = 'active'" if active_only else ""
        if not equal_weight:
            row = conn.execute(
                f"SELECT SUM(q.operating_income_musd), SUM(q.revenue_musd) "
                f"FROM quarterly_financials q JOIN companies c ON q.ticker = c.ticker "
                f"WHERE c.sector = ? AND q.{yr_col} = ? {status_clause}",
                (sector, yr),
            ).fetchone()
            return round((row[0] / row[1]) * 100.0, 2)
        rows = conn.execute(
            f"SELECT q.ticker, SUM(q.operating_income_musd) AS op, SUM(q.revenue_musd) AS rev "
            f"FROM quarterly_financials q JOIN companies c ON q.ticker = c.ticker "
            f"WHERE c.sector = ? AND q.{yr_col} = ? {status_clause} GROUP BY q.ticker",
            (sector, yr),
        ).fetchall()
        margins = [(r["op"] / r["rev"]) * 100.0 for r in rows]
        return round(sum(margins) / len(margins), 2)

    f5_seed_q = (
        "Across ALL companies in the Software sector (including delisted companies, survivorship-bias-free), "
        "what was the aggregate revenue-weighted FY2025 operating margin percentage (total operating income divided by total revenue), "
        "rounded to 2 decimal places?"
    )
    seeds.append(
        SeedSpec(
            family_id="sql_sector_op_margin",
            regime="B_sql",
            seed_query=f5_seed_q,
            ground_truth=_sector_margin("Software", 2025, active_only=False),
            uses_sql=True,
            description="Survivorship-bias-free sector aggregate revenue-weighted fiscal-year operating margin percentage.",
        )
    )

    sectors = ["Software", "Semiconductors", "Retail"]
    eq_idx = 0
    for sec in sectors:
        for fy in (2023, 2024, 2025):
            if sec == "Software" and fy == 2025:
                continue
            eq_idx += 1
            q = (
                f"Across ALL companies in the {sec} sector (including delisted companies, survivorship-bias-free), "
                f"what was the aggregate revenue-weighted FY{fy} operating margin percentage (total operating income divided by total revenue), "
                f"rounded to 2 decimal places?"
            )
            items.append(BenchmarkItem(f"B_secmgn_eq_{eq_idx:02d}", "sql_sector_op_margin", "B_sql", "equirational", "none", q, _sector_margin(sec, fy, active_only=False)))
    # Add 6 natural phrasal variations of the same survivorship-inclusive equirational query
    for sec in sectors:
        for fy in (2024, 2025):
            eq_idx += 1
            q = (
                f"Including both active and delisted constituents in the {sec} sector, compute the FY{fy} "
                f"aggregate operating margin in percent (sum of operating_income_musd / sum of revenue_musd * 100), "
                f"rounded to 2 decimal places."
            )
            items.append(BenchmarkItem(f"B_secmgn_eq_{eq_idx:02d}", "sql_sector_op_margin", "B_sql", "equirational", "none", q, _sector_margin(sec, fy, active_only=False)))

    # Semantic traps for Family 5:
    # (a) Active-only filter (excludes delisted losers -> huge margin jump in FY2025!)
    trap_idx = 0
    for sec in sectors:
        for fy in (2024, 2025):
            trap_idx += 1
            q = (
                f"Restricting strictly to ACTIVE companies only (status = 'active', excluding delisted companies) in the {sec} sector, "
                f"what was the aggregate revenue-weighted FY{fy} operating margin percentage, rounded to 2 decimal places?"
            )
            items.append(BenchmarkItem(f"B_secmgn_trap_{trap_idx:02d}", "sql_sector_op_margin", "B_sql", "semantic_trap", "active_only_vs_all", q, _sector_margin(sec, fy, active_only=True)))

    # (b) Equal-weighted mean of company operating margins instead of revenue-weighted aggregate
    for sec in sectors:
        for fy in (2024, 2025):
            trap_idx += 1
            q = (
                f"Across ALL companies in the {sec} sector (including delisted companies), what was the EQUAL-WEIGHTED "
                f"simple average of each company's FY{fy} operating margin percentage (NOT revenue-weighted), rounded to 2 decimal places?"
            )
            items.append(BenchmarkItem(f"B_secmgn_trap_{trap_idx:02d}", "sql_sector_op_margin", "B_sql", "semantic_trap", "equal_vs_revenue_weighted", q, _sector_margin(sec, fy, active_only=False, equal_weight=True)))

    # =========================================================================
    # FAMILY 6 (Regime B — SQL): Fiscal Q4 Revenue Seasonality Share %
    # =========================================================================
    def _q4_share(ticker: str, yr: int, *, calendar: bool = False) -> float:
        y_col = "calendar_year" if calendar else "fiscal_year"
        q_col = "calendar_quarter" if calendar else "fiscal_quarter"
        q4 = conn.execute(f"SELECT SUM(revenue_musd) FROM quarterly_financials WHERE ticker=? AND {y_col}=? AND {q_col}=4", (ticker, yr)).fetchone()[0]
        tot = conn.execute(f"SELECT SUM(revenue_musd) FROM quarterly_financials WHERE ticker=? AND {y_col}=?", (ticker, yr)).fetchone()[0]
        return round((q4 / tot) * 100.0, 2)

    f6_seed_q = (
        "For ticker MRKT in FY2025, what percentage of full fiscal-year revenue was generated in fiscal Q4 "
        "(fiscal_quarter = 4 divided by full fiscal_year revenue), rounded to 2 decimal places?"
    )
    seeds.append(
        SeedSpec(
            family_id="sql_q4_rev_share",
            regime="B_sql",
            seed_query=f6_seed_q,
            ground_truth=_q4_share("MRKT", 2025, calendar=False),
            uses_sql=True,
            description="Fiscal Q4 share of full fiscal-year revenue in percent.",
        )
    )

    eq_idx = 0
    for tk in all_tickers:
        for fy in (2024, 2025):
            if tk == "MRKT" and fy == 2025:
                continue
            eq_idx += 1
            if eq_idx <= 16:
                q = (
                    f"For ticker {tk} in FY{fy}, what percentage of full fiscal-year revenue was generated in fiscal Q4 "
                    f"(fiscal_quarter = 4 divided by full fiscal_year revenue), rounded to 2 decimal places?"
                )
                items.append(BenchmarkItem(f"B_q4shr_eq_{eq_idx:02d}", "sql_q4_rev_share", "B_sql", "equirational", "none", q, _q4_share(tk, fy, calendar=False)))

    # Semantic traps for Family 6:
    # (a) Calendar Q4 share of Calendar Year revenue on non-Dec fiscal companies!
    trap_idx = 0
    for tk in non_dec_tickers:
        trap_idx += 1
        q = (
            f"For ticker {tk} in CY2025, what percentage of full CALENDAR-year 2025 revenue was generated in CALENDAR Q4 "
            f"(calendar_quarter = 4 divided by full calendar_year 2025 revenue), rounded to 2 decimal places?"
        )
        items.append(BenchmarkItem(f"B_q4shr_trap_{trap_idx:02d}", "sql_q4_rev_share", "B_sql", "semantic_trap", "calendar_q4_vs_fiscal_q4", q, _q4_share(tk, 2025, calendar=True)))

    # (b) Fiscal Q1 share instead of Fiscal Q4 share!
    for tk in ("MRKT", "ORBI", "AETH", "PHOT", "KSTL", "HRBR"):
        trap_idx += 1
        q1 = conn.execute("SELECT SUM(revenue_musd) FROM quarterly_financials WHERE ticker=? AND fiscal_year=2025 AND fiscal_quarter=1", (tk,)).fetchone()[0]
        tot = conn.execute("SELECT SUM(revenue_musd) FROM quarterly_financials WHERE ticker=? AND fiscal_year=2025", (tk,)).fetchone()[0]
        gt = round((q1 / tot) * 100.0, 2)
        q = (
            f"For ticker {tk} in FY2025, what percentage of full fiscal-year revenue was generated in fiscal Q1 "
            f"(fiscal_quarter = 1 divided by full fiscal_year revenue), rounded to 2 decimal places?"
        )
        items.append(BenchmarkItem(f"B_q4shr_trap_{trap_idx:02d}", "sql_q4_rev_share", "B_sql", "semantic_trap", "fq1_vs_fq4", q, gt))

    return seeds, items
