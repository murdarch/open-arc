from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # Stage 3: Extract parameters in one SLM call
    fields = [
        {
            "name": "sector",
            "prompt": "Extract the sector or industry name whose companies should be included, e.g. 'Software'.",
            "type": "string",
            "allowed_values": ["Software", "Technology", "Healthcare", "Finance", "Energy", "Consumer", "Industrial", "Materials", "Utilities", "Telecom"]
        },
        {
            "name": "fiscal_year",
            "prompt": "Extract the fiscal year for the financial records, e.g. 2025 from 'FY2025'.",
            "type": "integer"
        },
        {
            "name": "include_delisted",
            "prompt": "Determine whether delisted companies should be included; true if the query says including delisted or survivorship-bias-free, false otherwise.",
            "type": "string",
            "allowed_values": ["true", "false"]
        },
        {
            "name": "rounding",
            "prompt": "Extract the number of decimal places for the final percentage, e.g. 2 from 'rounded to 2 decimal places'.",
            "type": "integer"
        }
    ]
    
    params = extract_bundle(ctx, query, fields)
    
    sector = params.get("sector", "Software")
    fiscal_year = int(params.get("fiscal_year", 2025))
    include_delisted_str = params.get("include_delisted", "true")
    include_delisted = include_delisted_str.lower() == "true"
    rounding = int(params.get("rounding", 2))
    
    # Stage 4: Prepare delisted filter
    if include_delisted:
        delisted_filter = "1=1"
    else:
        delisted_filter = "c.status <> 'delisted'"
    
    # Stage 4: Fetch sector aggregates
    sql = f"""
    SELECT SUM(q.revenue_musd) AS total_revenue, SUM(q.operating_income_musd) AS total_operating_income 
    FROM companies c 
    JOIN quarterly_financials q ON q.ticker = c.ticker 
    WHERE c.sector = ? AND q.fiscal_year = ? AND ({delisted_filter})
    """
    
    # Note: The delisted_filter is constructed safely from boolean logic, not user input directly in SQL string interpolation for the filter part, 
    # but sector and fiscal_year are parameterized.
    # However, the template in Stage 4 used string interpolation for delisted_filter. 
    # Since delisted_filter is derived from a boolean flag, it is safe.
    # We use parameterized query for sector and fiscal_year.
    
    rows = invoke_tool(ctx, "sql_query", {"sql": sql, "params": [sector, fiscal_year]})
    
    if not rows or rows[0]["total_revenue"] is None or rows[0]["total_revenue"] == 0:
        total_revenue = 0.0
        total_operating_income = 0.0
    else:
        total_revenue = float(rows[0]["total_revenue"])
        total_operating_income = float(rows[0]["total_operating_income"])
    
    # Stage 4: Compute margin
    if total_revenue != 0:
        margin = 100.0 * total_operating_income / total_revenue
    else:
        margin = 0.0
        
    margin = round(margin, rounding)
    
    # Stage 4: Narrate result
    narrate(ctx, f"Aggregate revenue-weighted {fiscal_year} operating margin for {sector} sector (including delisted companies: {include_delisted}) is {margin}%.")
    
    return float(margin)
