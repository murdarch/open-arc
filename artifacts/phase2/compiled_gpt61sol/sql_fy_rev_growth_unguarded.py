"""Compute a ticker's full fiscal-year year-over-year revenue growth percentage from quarterly financials. Unguarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool


_FIELDS = [{'name': 'ticker',
  'prompt': 'Extract the company ticker symbol, uppercase, without possessive punctuation.',
  'type': 'string'},
 {'name': 'year',
  'prompt': 'Extract the target year whose growth is requested, not the preceding comparison year.',
  'type': 'integer'}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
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
