from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # Stage 3: Extract parameters and preconditions in a single bundle
    fields = [
        # Parameters
        {"name": "ticker", "type": "string", "prompt": "Extract the company ticker symbol from the query."},
        {"name": "fiscal_year", "type": "integer", "prompt": "Extract the fiscal year from the query."},
        {"name": "target_fiscal_quarter", "type": "string", "prompt": "Extract the fiscal quarter whose revenue is used as the numerator."},
        {"name": "rounding_decimals", "type": "integer", "prompt": "Extract the number of decimal places to which the final percentage should be rounded."},
        # Preconditions
        {"name": "period_basis", "type": "string", "prompt": "Determine whether the query asks for fiscal-period or calendar-period data.", "allowed_values": ["fiscal", "calendar"]},
        {"name": "year_basis", "type": "string", "prompt": "Determine whether the year 2025 is intended as a fiscal year or a calendar year.", "allowed_values": ["fiscal_year", "calendar_year"]},
        {"name": "quarter_basis", "type": "string", "prompt": "Determine whether Q4 is intended as a fiscal quarter or a calendar quarter.", "allowed_values": ["fiscal_quarter", "calendar_quarter"]},
        {"name": "target_quarter", "type": "string", "prompt": "Identify which quarter is used as the numerator in the percentage calculation.", "allowed_values": ["Q4", "Q1", "Q2", "Q3"]},
        {"name": "metric_identity", "type": "string", "prompt": "Identify the financial metric used in the percentage calculation.", "allowed_values": ["revenue_musd", "operating_income_musd"]},
        {"name": "denominator_scope", "type": "string", "prompt": "Determine what the denominator of the percentage represents.", "allowed_values": ["full_fiscal_year_sum", "trailing_four_quarters", "single_quarter_only", "calendar_year_sum"]},
        {"name": "output_convention", "type": "string", "prompt": "Determine whether the result should be returned as a percentage, a fraction, or basis points.", "allowed_values": ["percentage", "fraction", "basis_points"]},
        {"name": "rounding_precision", "type": "string", "prompt": "Determine the number of decimal places required for the final result.", "allowed_values": ["2", "0", "1", "4"]},
        {"name": "company_scope", "type": "string", "prompt": "Determine whether the calculation is for a single ticker or a broader company universe.", "allowed_values": ["single_ticker", "universe"]}
    ]
    
    bundle = extract_bundle(ctx, query, fields)
    
    # Check preconditions
    check_precondition(ctx, "period_basis", bundle["period_basis"], "fiscal", reason="The query explicitly says FY2025 and fiscal Q4, so the calculation must use fiscal periods rather than calendar periods.")
    check_precondition(ctx, "year_basis", bundle["year_basis"], "fiscal_year", reason="The phrase FY2025 identifies the year as a fiscal year, not a calendar year.")
    check_precondition(ctx, "quarter_basis", bundle["quarter_basis"], "fiscal_quarter", reason="The query explicitly says fiscal Q4, so the numerator must use fiscal_quarter rather than calendar_quarter.")
    check_precondition(ctx, "target_quarter", bundle["target_quarter"], "Q4", reason="The query asks for revenue generated in fiscal Q4, so Q4 is the numerator quarter.")
    check_precondition(ctx, "metric_identity", bundle["metric_identity"], "revenue_musd", reason="The query asks for revenue, not operating income, so the metric must be revenue_musd.")
    check_precondition(ctx, "denominator_scope", bundle["denominator_scope"], "full_fiscal_year_sum", reason="The query asks for the percentage of full fiscal-year revenue, so the denominator is the sum of revenue across all fiscal quarters in the fiscal year.")
    check_precondition(ctx, "output_convention", bundle["output_convention"], "percentage", reason="The query explicitly asks for a percentage.")
    check_precondition(ctx, "rounding_precision", bundle["rounding_precision"], "2", reason="The query explicitly requires rounding to 2 decimal places.")
    check_precondition(ctx, "company_scope", bundle["company_scope"], "single_ticker", reason="The query specifies ticker MRKT, so the calculation is scoped to one company rather than a universe of companies.")
    
    # Extract parameters from bundle
    ticker = bundle["ticker"]
    fiscal_year = bundle["fiscal_year"]
    target_fiscal_quarter = bundle["target_fiscal_quarter"]
    rounding_decimals = bundle["rounding_decimals"]
    
    # Parse target fiscal quarter
    target_fiscal_quarter_int = int(str(target_fiscal_quarter).replace('Q', ''))
    
    # Fetch company fiscal calendar (optional, but part of plan)
    sql_company = "SELECT ticker, fiscal_year_end_month FROM companies WHERE ticker = ?;"
    invoke_tool(ctx, "sql_query", {"sql": sql_company, "params": [ticker]})
    
    # Fetch fiscal year revenue
    sql_revenue = """
    SELECT 
        SUM(CASE WHEN fiscal_quarter = ? THEN revenue_musd ELSE 0 END) AS target_revenue_musd, 
        SUM(revenue_musd) AS full_fiscal_year_revenue_musd 
    FROM quarterly_financials 
    WHERE ticker = ? AND fiscal_year = ?;
    """
    results = invoke_tool(ctx, "sql_query", {"sql": sql_revenue, "params": [target_fiscal_quarter_int, ticker, fiscal_year]})
    
    if not results:
        return 0.0
        
    row = results[0]
    target_revenue_musd = row["target_revenue_musd"]
    full_fiscal_year_revenue_musd = row["full_fiscal_year_revenue_musd"]
    
    # Compute share
    if full_fiscal_year_revenue_musd is None or full_fiscal_year_revenue_musd == 0:
        result = 0.0
    else:
        result = round(float(target_revenue_musd) / float(full_fiscal_year_revenue_musd) * 100, int(rounding_decimals))
        
    # Narrate result
    narrate(ctx, f"For {ticker} in FY{fiscal_year}, {target_fiscal_quarter} generated {result}% of full fiscal-year revenue.")
    
    return result
