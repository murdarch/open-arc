"""Compute fiscal Q4 revenue as a percentage of full fiscal-year revenue for a ticker. Unguarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool


_FIELDS = [{'name': 'ticker',
  'prompt': 'Extract the company ticker symbol, uppercase, without possessive punctuation.',
  'type': 'string'},
 {'name': 'year',
  'prompt': 'Extract the target year of the requested quarterly share of full-year revenue.',
  'type': 'integer'}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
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
