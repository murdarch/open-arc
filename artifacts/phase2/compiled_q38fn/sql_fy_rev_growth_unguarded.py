from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # 1. Extract parameters using extract_bundle
    fields = [
        {"name": "ticker", "prompt": "Extract the company ticker symbol from the query.", "type": "string"},
        {"name": "fiscal_year", "prompt": "Extract the target fiscal year for which year-over-year growth is requested.", "type": "integer"},
        {"name": "metric", "prompt": "Extract the financial metric being compared, such as revenue_musd.", "type": "string", "allowed_values": ["revenue_musd", "operating_income_musd"]},
        {"name": "comparison", "prompt": "Extract the comparison type, defaulting to year_over_year if the query asks for growth versus the prior year.", "type": "string", "allowed_values": ["year_over_year"]},
        {"name": "rounding", "prompt": "Extract the number of decimal places to round the final percentage to.", "type": "integer"},
        {"name": "tables", "prompt": "Extract the data table or tables to query, defaulting to quarterly_financials if quarterly financials are implied.", "type": "string", "allowed_values": ["quarterly_financials"]}
    ]
    
    params = extract_bundle(ctx, query, fields)
    
    ticker = params.get("ticker")
    fiscal_year = int(params.get("fiscal_year"))
    metric = params.get("metric", "revenue_musd")
    comparison = params.get("comparison", "year_over_year")
    rounding = int(params.get("rounding", 2))
    table = params.get("tables", "quarterly_financials")
    
    # Ensure metric is a valid column name
    if metric not in ["revenue_musd", "operating_income_musd"]:
        metric = "revenue_musd"
        
    # Ensure table is valid
    if table not in ["quarterly_financials"]:
        table = "quarterly_financials"

    prior_year = fiscal_year - 1
    
    # 2. Query quarterly financials for current and prior fiscal year
    # Note: Using parameterized query for safety, but table/column names are validated above.
    sql = f"SELECT ticker, fiscal_year, fiscal_quarter, period_end, {metric} FROM {table} WHERE ticker = ? AND fiscal_year IN (?, ?) ORDER BY fiscal_year, fiscal_quarter;"
    rows = invoke_tool(ctx, "sql_query", {"sql": sql, "params": [ticker, fiscal_year, prior_year]})
    
    # 3. Compute YoY growth
    current_total = 0.0
    prior_total = 0.0
    
    for row in rows:
        fy = int(row["fiscal_year"])
        val = float(row[metric])
        if fy == fiscal_year:
            current_total += val
        elif fy == prior_year:
            prior_total += val
            
    if prior_total == 0:
        growth = 0.0
    else:
        growth = (current_total / prior_total - 1) * 100
        
    growth = round(growth, rounding)
    
    # 4. Narrate
    narration = f"{ticker} FY{fiscal_year} {metric} year-over-year growth is {growth}%"
    narrate(ctx, narration)
    
    return float(growth)
