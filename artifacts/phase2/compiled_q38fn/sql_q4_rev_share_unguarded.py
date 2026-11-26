from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # 1. Extract parameters using extract_bundle
    fields = [
        {
            "name": "ticker",
            "prompt": "Extract the company ticker symbol from the query. It may appear as a stock ticker, company identifier, or in phrases like 'ticker MRKT', 'MRKT', or 'company MRKT'. Return the uppercase ticker symbol.",
            "type": "string"
        },
        {
            "name": "fiscal_year",
            "prompt": "Extract the fiscal year from the query. It may appear as 'FY2025', 'fiscal year 2025', 'FY 2025', or '2025 fiscal year'. Return the four-digit year as an integer.",
            "type": "integer"
        },
        {
            "name": "target_quarter",
            "prompt": "Extract the target fiscal quarter from the query. It may appear as 'Q4', 'fiscal Q4', 'fiscal quarter 4', 'fourth fiscal quarter', or 'quarter 4'. Return the quarter number as an integer from 1 to 4.",
            "type": "integer"
        }
    ]
    
    params = extract_bundle(ctx, query, fields)
    ticker = params["ticker"]
    fiscal_year = params["fiscal_year"]
    target_quarter = params["target_quarter"]

    # 2. Query quarterly financials for the given ticker and fiscal year
    sql_financials = "SELECT fiscal_quarter, revenue_musd FROM quarterly_financials WHERE ticker = ? AND fiscal_year = ? ORDER BY fiscal_quarter;"
    financials = invoke_tool(ctx, "sql_query", {"sql": sql_financials, "params": [ticker, fiscal_year]})

    # 3. Compute target quarter revenue and total fiscal year revenue
    target_revenue = 0.0
    total_revenue = 0.0
    
    for row in financials:
        total_revenue += row["revenue_musd"]
        if row["fiscal_quarter"] == target_quarter:
            target_revenue = row["revenue_musd"]

    # 4. Calculate percentage
    if total_revenue == 0:
        percentage = 0.0
    else:
        percentage = (target_revenue / total_revenue) * 100.0

    # 5. Narrate the result
    narration = f"For {ticker} in FY{fiscal_year}, fiscal Q{target_quarter} revenue was {target_revenue:.2f} MUSD out of total FY revenue {total_revenue:.2f} MUSD, which is {percentage:.2f}%."
    narrate(ctx, narration)

    # 6. Return rounded result
    return round(float(percentage), 2)
