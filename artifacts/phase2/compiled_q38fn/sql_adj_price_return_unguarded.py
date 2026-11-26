from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition
import math

def run_arc(ctx, query: str) -> float:
    # Extract parameters in one call
    fields = [
        {"name": "ticker", "prompt": "Extract the stock ticker symbol from the query.", "type": "string"},
        {"name": "start_date", "prompt": "Extract the start date for the return calculation and normalize it to YYYY-MM-DD format.", "type": "string"},
        {"name": "end_date", "prompt": "Extract the end date for the return calculation and normalize it to YYYY-MM-DD format.", "type": "string"},
        {"name": "decimal_places", "prompt": "Extract the number of decimal places to round the final percentage return to. If not specified, default to 2.", "type": "integer"}
    ]
    
    params = extract_bundle(ctx, query, fields)
    
    ticker = params.get("ticker")
    start_date = params.get("start_date")
    end_date = params.get("end_date")
    decimal_places = params.get("decimal_places", 2)
    
    # Ensure decimal_places is an integer
    if not isinstance(decimal_places, int):
        try:
            decimal_places = int(decimal_places)
        except:
            decimal_places = 2

    # Fetch split-adjusted prices
    sql = "SELECT ticker, trade_date, raw_close, split_factor_cumulative, adj_close FROM daily_prices WHERE ticker = ? AND trade_date IN (?, ?) ORDER BY trade_date;"
    rows = invoke_tool(ctx, "sql_query", {"sql": sql, "params": [ticker, start_date, end_date]})
    
    # Map trade_date to adj_close
    price_map = {}
    for row in rows:
        price_map[row["trade_date"]] = row["adj_close"]
    
    start_adj_close = price_map.get(start_date)
    end_adj_close = price_map.get(end_date)
    
    if start_adj_close is None or end_adj_close is None:
        return 0.0
    
    # Compute split-adjusted percentage return
    if start_adj_close == 0:
        return 0.0
        
    return_percent = (end_adj_close / start_adj_close - 1) * 100
    result = round(return_percent, decimal_places)
    
    # Narrate the result
    narrate(ctx, f"Split-adjusted percentage price return for {ticker} from {start_date} to {end_date}: {result}%")
    
    return float(result)
