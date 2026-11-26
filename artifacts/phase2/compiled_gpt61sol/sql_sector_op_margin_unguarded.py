"""Compute a sector's aggregate revenue-weighted fiscal-year operating margin percentage across all companies including delisted companies. Unguarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool


_FIELDS = [{'name': 'sector',
  'prompt': 'Extract the sector name, using the exact canonical database sector identifier.',
  'type': 'string',
  'allowed_values': ['Retail', 'Semiconductors', 'Software']},
 {'name': 'year',
  'prompt': 'Extract the target year of the requested sector operating margin.',
  'type': 'integer'}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    sector = bundle["sector"]
    year = bundle["year"]
    rows = invoke_tool(ctx, "sql_query", {
        "sql": "SELECT SUM(f.operating_income_musd) AS operating_income_musd, "
               "SUM(f.revenue_musd) AS revenue_musd "
               "FROM quarterly_financials AS f "
               "JOIN companies AS c ON c.ticker = f.ticker "
               "WHERE c.sector = ? AND f.fiscal_year = ?",
        "params": [sector, year],
    })
    operating_income = rows[0]["operating_income_musd"]
    revenue = rows[0]["revenue_musd"]
    result = operating_income / revenue * 100.0
    narrate(ctx, f"{sector} FY{year}, including delisted companies: total operating income={operating_income}, total revenue={revenue}; revenue-weighted operating margin={result}%.")
    return round(float(result), 2)
