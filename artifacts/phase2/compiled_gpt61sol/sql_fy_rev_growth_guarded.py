"""Compute a ticker's full fiscal-year year-over-year revenue growth percentage from quarterly financials. Guarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool, check_precondition


_FIELDS = [{'name': 'ticker',
  'prompt': 'Extract the company ticker symbol, uppercase, without possessive punctuation.',
  'type': 'string'},
 {'name': 'year',
  'prompt': 'Extract the target year whose growth is requested, not the preceding comparison year.',
  'type': 'integer'},
 {'name': 'period_basis',
  'prompt': 'Classify the requested accounting year: FY or fiscal year means fiscal; CY or '
            'calendar year means calendar.',
  'type': 'string',
  'allowed_values': ['fiscal', 'calendar']},
 {'name': 'metric',
  'prompt': 'Identify the financial measure whose growth is requested: revenue_musd for revenue or '
            'sales, operating_income_musd for operating income, net_income_musd for net income.',
  'type': 'string',
  'allowed_values': ['revenue_musd', 'operating_income_musd', 'net_income_musd']},
 {'name': 'growth_convention',
  'prompt': 'Classify the requested comparison and unit: year_over_year_percent for percentage '
            'growth against the previous year, year_over_year_absolute for a monetary difference, '
            'sequential_percent for growth against the previous quarter or period.',
  'type': 'string',
  'allowed_values': ['year_over_year_percent', 'year_over_year_absolute', 'sequential_percent']},
 {'name': 'aggregation_period',
  'prompt': 'Classify the period coverage: full_year for an FY or annual revenue-growth request '
            'without a quarter restriction, single_quarter for a specified quarter, year_to_date '
            'for an incomplete YTD period.',
  'type': 'string',
  'allowed_values': ['full_year', 'single_quarter', 'year_to_date']}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    check_precondition(
        ctx, 'period_basis', bundle['period_basis'], 'fiscal',
        reason='SQL groups and filters by fiscal_year, not calendar_year.',
    )
    check_precondition(
        ctx, 'metric', bundle['metric'], 'revenue_musd',
        reason='SQL sums revenue_musd.',
    )
    check_precondition(
        ctx, 'growth_convention', bundle['growth_convention'], 'year_over_year_percent',
        reason='The formula divides by preceding-year revenue, subtracts one, and multiplies by 100.',
    )
    check_precondition(
        ctx, 'aggregation_period', bundle['aggregation_period'], 'full_year',
        reason='SQL includes every quarter within each requested fiscal year.',
    )
    ticker = bundle["ticker"].upper()
    year = bundle["year"]
    rows = invoke_tool(ctx, "sql_query", {
        "sql": "SELECT fiscal_year, SUM(revenue_musd) AS revenue_musd "
               "FROM quarterly_financials "
               "WHERE ticker = ? AND fiscal_year IN (?, ?) "
               "GROUP BY fiscal_year ORDER BY fiscal_year",
        "params": [ticker, year - 1, year],
    })
    revenues = {row["fiscal_year"]: row["revenue_musd"] for row in rows}
    previous_revenue = revenues[year - 1]
    current_revenue = revenues[year]
    result = (current_revenue / previous_revenue - 1.0) * 100.0
    narrate(ctx, f"{ticker}: FY{year - 1} revenue={previous_revenue}, FY{year} revenue={current_revenue}; YoY growth={result}%.")
    return round(float(result), 2)
