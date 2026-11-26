"""Compute annualized Sharpe ratio from mean monthly return, monthly return standard deviation, and monthly risk-free rate using sqrt(12). Unguarded seed compilation."""

import math

from open_arc.primitives import extract_bundle, narrate


_FIELDS = [{'name': 'mean_return',
  'prompt': 'Extract the numeric mean strategy return in the units stated, e.g. a return written '
            'as 1.4% has numeric value 1.4.',
  'type': 'float'},
 {'name': 'volatility',
  'prompt': 'Extract the numeric standard deviation of strategy returns in the same return units; '
            'do not annualize.',
  'type': 'float'},
 {'name': 'risk_free_rate',
  'prompt': 'Extract the numeric risk-free rate as stated, in the same return units; do not '
            'convert its frequency.',
  'type': 'float'}]
_ANNUALIZATION = math.sqrt(12.0)


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    mean_return = bundle["mean_return"]
    volatility = bundle["volatility"]
    risk_free_rate = bundle["risk_free_rate"]
    result = (mean_return - risk_free_rate) / volatility * _ANNUALIZATION
    narrate(ctx, f"Monthly excess return={mean_return - risk_free_rate}, monthly volatility={volatility}; sqrt(12)-annualized Sharpe={result}.")
    return round(float(result), 2)
