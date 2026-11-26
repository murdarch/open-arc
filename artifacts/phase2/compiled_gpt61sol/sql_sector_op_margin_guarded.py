"""Compute a sector's aggregate revenue-weighted fiscal-year operating margin percentage across all companies including delisted companies. Guarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool, check_precondition


_FIELDS = [{'name': 'sector',
  'prompt': 'Extract the sector name, using the exact canonical database sector identifier.',
  'type': 'string',
  'allowed_values': ['Retail', 'Semiconductors', 'Software']},
 {'name': 'year',
  'prompt': 'Extract the target year of the requested sector operating margin.',
  'type': 'integer'},
 {'name': 'period_basis',
  'prompt': 'Classify the requested accounting year: FY or fiscal year means fiscal; CY or '
            'calendar year means calendar.',
  'type': 'string',
  'allowed_values': ['fiscal', 'calendar']},
 {'name': 'universe_scope',
  'prompt': 'Identify the company universe: all_including_delisted for all companies including '
            'delisted or survivorship-bias-free; active_only for currently active or surviving '
            'companies only; delisted_only for only delisted companies.',
  'type': 'string',
  'allowed_values': ['all_including_delisted', 'active_only', 'delisted_only']},
 {'name': 'weighting',
  'prompt': 'Classify aggregation: revenue_weighted for total operating income divided by total '
            'revenue or explicitly revenue-weighted; equal_weighted for an arithmetic average of '
            'individual company margins.',
  'type': 'string',
  'allowed_values': ['revenue_weighted', 'equal_weighted']},
 {'name': 'metric',
  'prompt': 'Identify the requested margin: operating_margin for operating income / revenue; '
            'net_margin for net income / revenue; gross_margin for gross profit / revenue.',
  'type': 'string',
  'allowed_values': ['operating_margin', 'net_margin', 'gross_margin']},
 {'name': 'output_unit',
  'prompt': 'Identify the requested margin unit: percent for a percentage, decimal for a '
            'fractional margin.',
  'type': 'string',
  'allowed_values': ['percent', 'decimal']}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    check_precondition(
        ctx, 'period_basis', bundle['period_basis'], 'fiscal',
        reason='SQL filters quarterly financials using fiscal_year.',
    )
    check_precondition(
        ctx, 'universe_scope', bundle['universe_scope'], 'all_including_delisted',
        reason='SQL has no listing-status filter and therefore includes active and delisted companies.',
    )
    check_precondition(
        ctx, 'weighting', bundle['weighting'], 'revenue_weighted',
        reason='The formula is a ratio of sector totals, not a mean of company ratios.',
    )
    check_precondition(
        ctx, 'metric', bundle['metric'], 'operating_margin',
        reason='SQL sums operating_income_musd as the numerator and revenue_musd as the denominator.',
    )
    check_precondition(
        ctx, 'output_unit', bundle['output_unit'], 'percent',
        reason='The compiled margin ratio is multiplied by 100.',
    )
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
