from open_arc.primitives import extract, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # 1. Extract parameters
    ticker = extract(ctx, query, "Extract the company ticker symbol mentioned in the query.", "string")
    fiscal_year = extract(ctx, query, "Extract the target fiscal year for the year-over-year growth calculation.", "integer")
    prior_fiscal_year = extract(ctx, query, "Extract the prior/base fiscal year if explicitly mentioned; otherwise infer it as fiscal_year - 1.", "integer")
    metric = extract(ctx, query, "Extract the financial metric to aggregate and compare, such as revenue_musd or revenue.", "string", allowed_values=["revenue_musd", "operating_income_musd"])
    rounding = extract(ctx, query, "Extract the number of decimal places to round the growth percentage to; default to 2 if not specified.", "integer")

    # 2. Infer prior fiscal year if not explicitly provided
    if prior_fiscal_year is None:
        prior_fiscal_year = fiscal_year - 1
    
    # 3. Normalize metric name to column name
    if metric == "revenue":
        metric_col = "revenue_musd"
    elif metric == "operating_income":
        metric_col = "operating_income_musd"
    else:
        metric_col = metric

    # 4. Fetch target year total
    sql_target = f"SELECT SUM({metric_col}) AS total FROM quarterly_financials WHERE ticker = ? AND fiscal_year = ?;"
    res_target = invoke_tool(ctx, "sql_query", {"sql": sql_target, "params": [ticker, fiscal_year]})
    target_total = res_target[0]["total"] if res_target and res_target[0]["total"] is not None else 0.0

    # 5. Fetch prior year total
    sql_prior = f"SELECT SUM({metric_col}) AS total FROM quarterly_financials WHERE ticker = ? AND fiscal_year = ?;"
    res_prior = invoke_tool(ctx, "sql_query", {"sql": sql_prior, "params": [ticker, prior_fiscal_year]})
    prior_total = res_prior[0]["total"] if res_prior and res_prior[0]["total"] is not None else 0.0

    # 6. Compute YoY growth
    if prior_total == 0:
        growth = 0.0
    else:
        growth = ((target_total - prior_total) / prior_total) * 100.0

    # 7. Narrate
    narrate(ctx, f"{ticker} FY{fiscal_year} {metric_col} growth vs FY{prior_fiscal_year}: {growth}%")

    # 8. Return rounded result
    return round(growth, rounding)
