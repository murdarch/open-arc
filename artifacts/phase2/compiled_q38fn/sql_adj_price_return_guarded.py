from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # Stage 3: Extract parameters and preconditions in a single bundle call
    fields = [
        {"name": "ticker", "type": "string", "prompt": "Extract the ticker symbol from the query."},
        {"name": "start_date", "type": "string", "prompt": "Extract the start trade date from the query in YYYY-MM-DD format."},
        {"name": "end_date", "type": "string", "prompt": "Extract the end trade date from the query in YYYY-MM-DD format."},
        {"name": "rounding_decimals", "type": "integer", "prompt": "Extract the number of decimal places to which the final percentage return should be rounded."},
        {"name": "price_basis", "type": "string", "prompt": "Determine whether the query requires split-adjusted prices, raw prices, or split-factor-ratio prices.", "allowed_values": ["split_adjusted", "raw", "split_factor_ratio"]},
        {"name": "return_metric", "type": "string", "prompt": "Determine whether the query asks for percentage price return, dollar return, or log return.", "allowed_values": ["percentage_price_return", "dollar_return", "log_return"]},
        {"name": "return_annualization", "type": "string", "prompt": "Determine whether the return is cumulative over the stated date range or annualized.", "allowed_values": ["cumulative_unannualized", "annualized"]},
        {"name": "return_direction", "type": "string", "prompt": "Determine whether the return is computed from the start date to the end date or from the end date to the start date.", "allowed_values": ["start_to_end", "end_to_start"]},
        {"name": "return_scope", "type": "string", "prompt": "Determine whether the return is price-only or total return including distributions.", "allowed_values": ["price_only", "total_return"]},
        {"name": "output_unit", "type": "string", "prompt": "Determine whether the final return should be expressed as a percentage or as a decimal fraction.", "allowed_values": ["percentage", "decimal_fraction"]}
    ]
    
    bundle = extract_bundle(ctx, query, fields)
    
    ticker = bundle["ticker"]
    start_date = bundle["start_date"]
    end_date = bundle["end_date"]
    rounding_decimals = bundle["rounding_decimals"]
    
    # Check preconditions
    check_precondition(ctx, "price_basis", bundle["price_basis"], "split_adjusted", reason="The query explicitly asks for a split-adjusted percentage price return.")
    check_precondition(ctx, "return_metric", bundle["return_metric"], "percentage_price_return", reason="The query explicitly asks for percentage price return.")
    check_precondition(ctx, "return_annualization", bundle["return_annualization"], "cumulative_unannualized", reason="The query asks for return from a start date to an end date without any annualization language.")
    check_precondition(ctx, "return_direction", bundle["return_direction"], "start_to_end", reason="The phrase from the start date to the end date implies using the end price relative to the start price.")
    check_precondition(ctx, "return_scope", bundle["return_scope"], "price_only", reason="The query explicitly says price return, not total return.")
    check_precondition(ctx, "output_unit", bundle["output_unit"], "percentage", reason="The query explicitly asks for percentage price return.")
    
    # Fetch split-adjusted closing prices
    sql = "SELECT MAX(CASE WHEN trade_date = ? THEN adj_close END) AS start_adj_close, MAX(CASE WHEN trade_date = ? THEN adj_close END) AS end_adj_close FROM daily_prices WHERE ticker = ? AND trade_date IN (?, ?);"
    params = [start_date, end_date, ticker, start_date, end_date]
    
    result = invoke_tool(ctx, "sql_query", {"sql": sql, "params": params})
    
    if not result or len(result) == 0:
        raise ValueError("No data found for the specified ticker and dates.")
        
    row = result[0]
    start_adj_close = row["start_adj_close"]
    end_adj_close = row["end_adj_close"]
    
    if start_adj_close is None or end_adj_close is None:
        raise ValueError("Missing split-adjusted closing price")
    if start_adj_close == 0:
        raise ValueError("Zero start price")
        
    # Compute split-adjusted percentage return
    percentage_return = round(((end_adj_close / start_adj_close) - 1.0) * 100.0, rounding_decimals)
    
    # Narrate result
    narrate(ctx, f"Split-adjusted prices for {ticker}: {start_date} adj_close={start_adj_close}, {end_date} adj_close={end_adj_close}. Percentage price return = {percentage_return:.{rounding_decimals}f}%")
    
    return float(percentage_return)
