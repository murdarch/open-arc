from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # Stage 3 Specification Parameters and Preconditions
    # We combine them into a single extract_bundle call for efficiency.
    
    fields = [
        # Parameters
        {
            "name": "ticker",
            "prompt": "Extract the company ticker symbol from the query (e.g., KSTL).",
            "type": "string"
        },
        {
            "name": "target_fiscal_year",
            "prompt": "Extract the target fiscal year from the query (e.g., FY2025 -> 2025).",
            "type": "integer"
        },
        {
            "name": "rounding_decimals",
            "prompt": "Extract the number of decimal places to round the result to (e.g., 2 decimal places -> 2).",
            "type": "integer"
        },
        # Preconditions
        {
            "name": "period_basis",
            "prompt": "Does the query specify a fiscal-year basis or a calendar-year basis?",
            "type": "string",
            "allowed_values": ["fiscal", "calendar"]
        },
        {
            "name": "metric_identity",
            "prompt": "Which financial metric is being compared?",
            "type": "string",
            "allowed_values": ["revenue_musd", "operating_income_musd", "net_income_musd"]
        },
        {
            "name": "growth_comparison_basis",
            "prompt": "What comparison basis is requested for the growth calculation?",
            "type": "string",
            "allowed_values": ["year_over_year", "quarter_over_quarter", "sequential_quarter"]
        },
        {
            "name": "target_period_scope",
            "prompt": "Is the target period a full fiscal year, a single fiscal quarter, or a trailing four-quarter period?",
            "type": "string",
            "allowed_values": ["full_fiscal_year", "single_fiscal_quarter", "trailing_four_quarters"]
        },
        {
            "name": "prior_period_basis",
            "prompt": "Which prior period is used for the year-over-year comparison?",
            "type": "string",
            "allowed_values": ["immediately_preceding_fiscal_year", "same_fiscal_year_prior_quarter", "calendar_year_prior"]
        },
        {
            "name": "fiscal_year_aggregation_method",
            "prompt": "How is fiscal-year revenue aggregated for the growth calculation?",
            "type": "string",
            "allowed_values": ["sum_fiscal_year_revenue", "average_fiscal_year_revenue", "single_quarter_revenue"]
        },
        {
            "name": "output_measure",
            "prompt": "Is the requested output a percentage, an absolute change, or a log return?",
            "type": "string",
            "allowed_values": ["percentage", "absolute_change", "log_return"]
        },
        {
            "name": "rounding_precision",
            "prompt": "How many decimal places should the final result be rounded to?",
            "type": "string",
            "allowed_values": ["2", "1", "0", "4"]
        }
    ]

    # Single SLM call to extract all parameters and preconditions
    bundle = extract_bundle(ctx, query, fields)

    # Check Preconditions
    # 1. period_basis
    check_precondition(ctx, "period_basis", bundle["period_basis"], "fiscal", reason="The query explicitly uses FY2025, indicating fiscal-year basis.")
    
    # 2. metric_identity
    check_precondition(ctx, "metric_identity", bundle["metric_identity"], "revenue_musd", reason="The query asks for revenue growth, not operating income or net income.")
    
    # 3. growth_comparison_basis
    check_precondition(ctx, "growth_comparison_basis", bundle["growth_comparison_basis"], "year_over_year", reason="The query explicitly says year-over-year.")
    
    # 4. target_period_scope
    check_precondition(ctx, "target_period_scope", bundle["target_period_scope"], "full_fiscal_year", reason="The query specifies FY2025 without naming a quarter, implying the full fiscal year.")
    
    # 5. prior_period_basis
    check_precondition(ctx, "prior_period_basis", bundle["prior_period_basis"], "immediately_preceding_fiscal_year", reason="FY2025 year-over-year growth compares against FY2024.")
    
    # 6. fiscal_year_aggregation_method
    check_precondition(ctx, "fiscal_year_aggregation_method", bundle["fiscal_year_aggregation_method"], "sum_fiscal_year_revenue", reason="A fiscal-year revenue growth query compares total fiscal-year revenue, not an average or a single quarter.")
    
    # 7. output_measure
    check_precondition(ctx, "output_measure", bundle["output_measure"], "percentage", reason="The query explicitly asks for growth percentage.")
    
    # 8. rounding_precision
    check_precondition(ctx, "rounding_precision", bundle["rounding_precision"], "2", reason="The query explicitly says rounded to 2 decimal places.")

    # Extract parameters from bundle
    ticker = bundle["ticker"]
    target_fiscal_year = bundle["target_fiscal_year"]
    rounding_decimals = bundle["rounding_decimals"]

    # Derive prior fiscal year
    prior_fiscal_year = target_fiscal_year - 1

    # Fetch fiscal year revenue
    # Using parameterized SQL to prevent injection and ensure correctness
    sql = """
    SELECT fiscal_year, SUM(revenue_musd) AS revenue_musd 
    FROM quarterly_financials 
    WHERE ticker = ? AND fiscal_year IN (?, ?) 
    GROUP BY fiscal_year 
    ORDER BY fiscal_year;
    """
    params = [ticker, target_fiscal_year, prior_fiscal_year]
    
    results = invoke_tool(ctx, "sql_query", {"sql": sql, "params": params})
    
    # Process results to get target and prior revenue
    target_revenue_musd = None
    prior_revenue_musd = None
    
    for row in results:
        if row["fiscal_year"] == target_fiscal_year:
            target_revenue_musd = row["revenue_musd"]
        elif row["fiscal_year"] == prior_fiscal_year:
            prior_revenue_musd = row["revenue_musd"]
            
    if target_revenue_musd is None or prior_revenue_musd is None:
        raise ValueError("Missing revenue data for one of the fiscal years.")
        
    if prior_revenue_musd == 0:
        raise ValueError("Prior year revenue is zero, cannot calculate growth.")

    # Compute growth percentage
    growth_percentage = round((target_revenue_musd / prior_revenue_musd - 1) * 100, rounding_decimals)
    
    # Narrate answer (optional, but good practice if required by context, though return value is float)
    # The prompt asks to return a float.
    
    return float(growth_percentage)
