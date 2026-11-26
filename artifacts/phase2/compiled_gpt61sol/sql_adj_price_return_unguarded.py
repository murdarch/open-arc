"""Compute cumulative split-adjusted percentage stock price return for a ticker between two exact trade dates. Unguarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool


_FIELDS = [{'name': 'ticker',
  'prompt': 'Extract the company ticker symbol, uppercase, without possessive punctuation.',
  'type': 'string'},
 {'name': 'start_date',
  'prompt': 'Extract the starting trade date in YYYY-MM-DD format.',
  'type': 'string'},
 {'name': 'end_date',
  'prompt': 'Extract the ending trade date in YYYY-MM-DD format.',
  'type': 'string'}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    ticker = bundle["ticker"].upper()
    start_date = bundle["start_date"]
    end_date = bundle["end_date"]
    rows = invoke_tool(ctx, "sql_query", {
        "sql": "SELECT trade_date, adj_close FROM daily_prices "
               "WHERE ticker = ? AND trade_date IN (?, ?) ORDER BY trade_date",
        "params": [ticker, start_date, end_date],
    })
    prices = {row["trade_date"]: row["adj_close"] for row in rows}
    start_price = prices[start_date]
    end_price = prices[end_date]
    result = (end_price / start_price - 1.0) * 100.0
    narrate(ctx, f"{ticker}: adjusted close {start_date}={start_price}, {end_date}={end_price}; cumulative price return={result}%.")
    return round(float(result), 2)
