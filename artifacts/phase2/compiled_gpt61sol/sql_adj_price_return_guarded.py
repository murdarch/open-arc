"""Compute cumulative split-adjusted percentage stock price return for a ticker between two exact trade dates. Guarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, invoke_tool, check_precondition


_FIELDS = [{'name': 'ticker',
  'prompt': 'Extract the company ticker symbol, uppercase, without possessive punctuation.',
  'type': 'string'},
 {'name': 'start_date',
  'prompt': 'Extract the starting trade date in YYYY-MM-DD format.',
  'type': 'string'},
 {'name': 'end_date',
  'prompt': 'Extract the ending trade date in YYYY-MM-DD format.',
  'type': 'string'},
 {'name': 'price_basis',
  'prompt': 'Identify the requested price basis: split_adjusted for split-adjusted or adjusted '
            'close, raw for raw or unadjusted close, split_factor_ratio for a ratio of split '
            'adjustment factors.',
  'type': 'string',
  'allowed_values': ['split_adjusted', 'raw', 'split_factor_ratio']},
 {'name': 'return_convention',
  'prompt': 'Classify the requested endpoint result: cumulative_percent for percentage price '
            'change between the dates without annualization, annualized_cagr for annualized '
            'geometric return, absolute_change for a currency difference, gross_ratio for ending '
            'price divided by starting price.',
  'type': 'string',
  'allowed_values': ['cumulative_percent', 'annualized_cagr', 'absolute_change', 'gross_ratio']},
 {'name': 'metric',
  'prompt': 'Identify whether the requested return is price_return (price movement only) or '
            'total_return (including dividends or distributions).',
  'type': 'string',
  'allowed_values': ['price_return', 'total_return']}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    check_precondition(
        ctx, 'price_basis', bundle['price_basis'], 'split_adjusted',
        reason='SQL reads adj_close rather than raw_close or split_factor_cumulative.',
    )
    check_precondition(
        ctx, 'return_convention', bundle['return_convention'], 'cumulative_percent',
        reason='The formula is the unannualized endpoint price ratio minus one, multiplied by 100.',
    )
    check_precondition(
        ctx, 'metric', bundle['metric'], 'price_return',
        reason='The database calculation uses prices only and contains no dividend or distribution cash flows.',
    )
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
