"""Compute fiscal Q4 revenue as a percentage of full fiscal-year revenue for a ticker. Guarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool, check_precondition


_FIELDS = [{'name': 'ticker',
  'prompt': 'Extract the company ticker symbol, uppercase, without possessive punctuation.',
  'type': 'string'},
 {'name': 'year',
  'prompt': 'Extract the target year of the requested quarterly share of full-year revenue.',
  'type': 'integer'},
 {'name': 'period_basis',
  'prompt': 'Identify the year and quarter basis: fiscal for FY or fiscal quarters; calendar for '
            'CY or calendar quarters.',
  'type': 'string',
  'allowed_values': ['fiscal', 'calendar']},
 {'name': 'quarter_target',
  'prompt': 'Identify the quarter whose share is requested, using Q1, Q2, Q3, or Q4.',
  'type': 'string',
  'allowed_values': ['Q1', 'Q2', 'Q3', 'Q4']},
 {'name': 'metric',
  'prompt': 'Identify the financial measure whose quarterly share is requested: revenue_musd for '
            'revenue or sales, operating_income_musd for operating income, net_income_musd for net '
            'income.',
  'type': 'string',
  'allowed_values': ['revenue_musd', 'operating_income_musd', 'net_income_musd']},
 {'name': 'denominator_basis',
  'prompt': 'Identify the share denominator: full_year for total revenue in the same full year; '
            'first_three_quarters for Q1-Q3 revenue only; prior_quarter for a comparison with the '
            'preceding quarter.',
  'type': 'string',
  'allowed_values': ['full_year', 'first_three_quarters', 'prior_quarter']},
 {'name': 'output_unit',
  'prompt': 'Identify the requested share unit: percent for a percentage share; decimal for an '
            'unscaled fraction.',
  'type': 'string',
  'allowed_values': ['percent', 'decimal']}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    check_precondition(
        ctx, 'period_basis', bundle['period_basis'], 'fiscal',
        reason='SQL filters fiscal_year and selects fiscal_quarter, not calendar columns.',
    )
    check_precondition(
        ctx, 'quarter_target', bundle['quarter_target'], 'Q4',
        reason='The numerator is fixed to fiscal_quarter = 4.',
    )
    check_precondition(
        ctx, 'metric', bundle['metric'], 'revenue_musd',
        reason='Both numerator and denominator sum revenue_musd.',
    )
    check_precondition(
        ctx, 'denominator_basis', bundle['denominator_basis'], 'full_year',
        reason='The denominator sums all fiscal quarters in the same fiscal year.',
    )
    check_precondition(
        ctx, 'output_unit', bundle['output_unit'], 'percent',
        reason='The Q4/full-year ratio is multiplied by 100.',
    )
    ticker = bundle["ticker"].upper()
    year = bundle["year"]
    rows = invoke_tool(ctx, "sql_query", {
        "sql": "SELECT SUM(CASE WHEN fiscal_quarter = 4 THEN revenue_musd ELSE 0 END) "
               "AS q4_revenue_musd, SUM(revenue_musd) AS revenue_musd "
               "FROM quarterly_financials WHERE ticker = ? AND fiscal_year = ?",
        "params": [ticker, year],
    })
    q4_revenue = rows[0]["q4_revenue_musd"]
    full_year_revenue = rows[0]["revenue_musd"]
    result = q4_revenue / full_year_revenue * 100.0
    narrate(ctx, f"{ticker} FY{year}: fiscal Q4 revenue={q4_revenue}, full fiscal-year revenue={full_year_revenue}; Q4 share={result}%.")
    return round(float(result), 2)
