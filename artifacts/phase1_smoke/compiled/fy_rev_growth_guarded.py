from open_arc.primitives import extract, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # 1. Extract parameters
    ticker = extract(ctx, query, "Extract the company ticker symbol from the query, e.g. KSTL.", str)
    fiscal_year = extract(ctx, query, "Extract the target fiscal year for the year-over-year comparison; the prior year is fiscal_year - 1.", int)

    # 2. Check Preconditions
    # Precondition: period_basis
    observed_period_basis = extract(ctx, query, "Determine whether the query aggregates and filters financial periods by fiscal_year or by calendar_year/calendar_quarter.", str, allowed_values=["fiscal", "calendar"])
    check_precondition(ctx, "period_basis", observed_period_basis, "fiscal", reason="The compiled logic filters and sums quarterly_financials by fiscal_year, not calendar_year.")

    # Precondition: price_basis
    observed_price_basis = extract(ctx, query, "Determine whether any price calculation uses split_adjusted/adj_close or raw_close; if no price table is used, mark not_applicable.", str, allowed_values=["split_adjusted", "raw", "not_applicable"])
    check_precondition(ctx, "price_basis", observed_price_basis, "not_applicable", reason="The compiled SQL uses only quarterly_financials and does not reference daily_prices, so no price basis is applied.")

    # Precondition: universe_scope
    observed_universe_scope = extract(ctx, query, "Determine whether the query restricts companies to active status or includes all companies including delisted ones.", str, allowed_values=["active_only", "all_including_delisted"])
    check_precondition(ctx, "universe_scope", observed_universe_scope, "all_including_delisted", reason="The compiled logic retrieves quarterly_financials by ticker without joining companies or filtering status, so delisted records are not excluded.")

    # Precondition: metric_identity
    observed_metric_identity = extract(ctx, query, "Determine which financial metric is summed for the growth calculation.", str, allowed_values=["revenue_musd", "operating_income_musd"])
    check_precondition(ctx, "metric_identity", observed_metric_identity, "revenue_musd", reason="The compiled logic sums revenue_musd, not operating_income_musd.")

    # 3. Execute SQL
    prior_fiscal_year = fiscal_year - 1
    sql = """
    SELECT 
        SUM(CASE WHEN fiscal_year = ? THEN revenue_musd ELSE 0 END) AS target_sum,
        SUM(CASE WHEN fiscal_year = ? THEN revenue_musd ELSE 0 END) AS prior_sum
    FROM quarterly_financials
    WHERE ticker = ? AND fiscal_year IN (?, ?);
    """
    params = [fiscal_year, prior_fiscal_year, ticker, fiscal_year, prior_fiscal_year]
    
    results = invoke_tool(ctx, "sql_query", {"sql": sql, "params": params})
    
    if not results:
        return 0.0
        
    row = results[0]
    target_sum = row.get("target_sum") or 0.0
    prior_sum = row.get("prior_sum") or 0.0

    # 4. Compute Growth
    if prior_sum == 0:
        growth_pct = 0.0
    else:
        growth_pct = ((target_sum - prior_sum) / prior_sum) * 100.0
    
    growth_pct = round(growth_pct, 2)
    
    return float(growth_pct)
