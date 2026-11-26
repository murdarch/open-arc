from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # Stage 3: Extract parameters and preconditions in a single bundle
    fields = [
        # Parameters
        {"name": "sector", "prompt": "Extract the sector name from the query.", "type": "string"},
        {"name": "fiscal_year", "prompt": "Extract the fiscal year (FY) from the query.", "type": "integer"},
        {"name": "include_delisted", "prompt": "Determine whether the query includes delisted companies.", "type": "string", "allowed_values": ["true", "false"]},
        {"name": "rounding", "prompt": "Extract the number of decimal places to round the final result.", "type": "integer"},
        # Preconditions
        {"name": "period_basis", "prompt": "Does the query specify fiscal-year basis or calendar-year basis?", "type": "string", "allowed_values": ["fiscal", "calendar"]},
        {"name": "fiscal_year_aggregation", "prompt": "Does the query aggregate the full fiscal year or a single fiscal quarter?", "type": "string", "allowed_values": ["full_fiscal_year", "single_fiscal_quarter"]},
        {"name": "universe_scope", "prompt": "Does the query include delisted companies or only active companies?", "type": "string", "allowed_values": ["all_including_delisted", "active_only"]},
        {"name": "aggregation_weighting", "prompt": "Is the aggregate margin revenue-weighted or equal-weighted?", "type": "string", "allowed_values": ["revenue_weighted", "equal_weighted"]},
        {"name": "metric_identity", "prompt": "Which margin metric is requested?", "type": "string", "allowed_values": ["operating_margin_percentage", "revenue_margin_percentage", "operating_income_musd", "revenue_musd"]},
        {"name": "numerator_metric", "prompt": "Which metric is used as the numerator?", "type": "string", "allowed_values": ["operating_income_musd", "revenue_musd", "net_income_musd"]},
        {"name": "denominator_metric", "prompt": "Which metric is used as the denominator?", "type": "string", "allowed_values": ["revenue_musd", "operating_income_musd", "total_assets_musd"]},
        {"name": "output_unit", "prompt": "Is the result requested as a percentage or a decimal fraction?", "type": "string", "allowed_values": ["percentage", "decimal_fraction"]},
        {"name": "calculation_method", "prompt": "Is the aggregate computed as a ratio of sums or as an average of company-level margins?", "type": "string", "allowed_values": ["ratio_of_sums", "average_of_company_margins"]}
    ]
    
    bundle = extract_bundle(ctx, query, fields)
    
    # Parse parameters
    sector = bundle["sector"]
    fiscal_year = int(bundle["fiscal_year"])
    include_delisted = bundle["include_delisted"].lower() == "true"
    rounding = int(bundle["rounding"])
    
    # Validate preconditions
    check_precondition(ctx, "period_basis", bundle["period_basis"], "fiscal", reason="The query explicitly says FY2025, indicating fiscal-year basis rather than calendar-year basis.")
    check_precondition(ctx, "fiscal_year_aggregation", bundle["fiscal_year_aggregation"], "full_fiscal_year", reason="The query asks for FY2025 aggregate operating margin, implying all quarters of the fiscal year.")
    
    expected_universe = "all_including_delisted" if include_delisted else "active_only"
    check_precondition(ctx, "universe_scope", bundle["universe_scope"], expected_universe, reason="The query explicitly says including delisted companies and survivorship-bias-free." if include_delisted else "The query implies active companies only.")
    
    check_precondition(ctx, "aggregation_weighting", bundle["aggregation_weighting"], "revenue_weighted", reason="The query explicitly says aggregate revenue-weighted operating margin.")
    check_precondition(ctx, "metric_identity", bundle["metric_identity"], "operating_margin_percentage", reason="The query asks for operating margin percentage.")
    check_precondition(ctx, "numerator_metric", bundle["numerator_metric"], "operating_income_musd", reason="The query defines the numerator as total operating income.")
    check_precondition(ctx, "denominator_metric", bundle["denominator_metric"], "revenue_musd", reason="The query defines the denominator as total revenue.")
    check_precondition(ctx, "output_unit", bundle["output_unit"], "percentage", reason="The query asks for operating margin percentage.")
    check_precondition(ctx, "calculation_method", bundle["calculation_method"], "ratio_of_sums", reason="The query specifies total operating income divided by total revenue, which is a ratio of sums.")
    
    # Fetch totals
    sql = """
    SELECT SUM(q.revenue_musd) AS total_revenue_musd, 
           SUM(q.operating_income_musd) AS total_operating_income_musd, 
           COUNT(DISTINCT c.ticker) AS company_count 
    FROM companies c 
    JOIN quarterly_financials q ON q.ticker = c.ticker 
    WHERE c.sector = ? 
      AND q.fiscal_year = ? 
      AND (? = 1 OR c.status = 'active')
    """
    params = [sector, fiscal_year, 1 if include_delisted else 0]
    rows = invoke_tool(ctx, "sql_query", {"sql": sql, "params": params})
    
    if not rows or rows[0]["total_revenue_musd"] is None or rows[0]["total_revenue_musd"] == 0:
        return 0.0
        
    total_revenue_musd = rows[0]["total_revenue_musd"]
    total_operating_income_musd = rows[0]["total_operating_income_musd"]
    company_count = rows[0]["company_count"]
    
    # Compute margin
    margin_pct = round(100.0 * total_operating_income_musd / total_revenue_musd, rounding)
    
    # Narrate
    narrate(ctx, f"Across ALL companies in the {sector} sector ({'including' if include_delisted else 'excluding'} delisted companies), aggregate revenue-weighted FY{fiscal_year} operating margin percentage = {margin_pct}% (total operating income {total_operating_income_musd} / total revenue {total_revenue_musd}), rounded to {rounding} decimal places.")
    
    return margin_pct
