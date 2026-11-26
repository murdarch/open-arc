"""Compute annualized Sharpe ratio from mean monthly return, monthly return standard deviation, and monthly risk-free rate using sqrt(12). Guarded seed compilation."""

import math

from open_arc.primitives import extract_bundle, narrate, check_precondition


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
  'type': 'float'},
 {'name': 'metric',
  'prompt': 'Identify the requested risk-adjusted performance metric: sharpe, sortino, or '
            'information_ratio.',
  'type': 'string',
  'allowed_values': ['sharpe', 'sortino', 'information_ratio']},
 {'name': 'observation_frequency',
  'prompt': 'Identify the time frequency of both mean strategy returns and return standard '
            'deviation: monthly, daily, or weekly.',
  'type': 'string',
  'allowed_values': ['monthly', 'daily', 'weekly']},
 {'name': 'annualization',
  'prompt': 'Identify the requested ratio multiplier: sqrt12 for sqrt(12), sqrt252 for sqrt(252), '
            'sqrt52 for sqrt(52), or none for an unannualized ratio.',
  'type': 'string',
  'allowed_values': ['sqrt12', 'sqrt252', 'sqrt52', 'none']},
 {'name': 'risk_free_frequency',
  'prompt': 'Identify the stated frequency of the risk-free rate itself: monthly, annual, or '
            'daily. Do not convert or infer a monthly rate from an annual quote.',
  'type': 'string',
  'allowed_values': ['monthly', 'annual', 'daily']}]
_ANNUALIZATION = math.sqrt(12.0)


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    check_precondition(
        ctx, 'metric', bundle['metric'], 'sharpe',
        reason='The numerator is excess return over the risk-free rate and the denominator is total return standard deviation.',
    )
    check_precondition(
        ctx, 'observation_frequency', bundle['observation_frequency'], 'monthly',
        reason='The seed statistics are monthly observations.',
    )
    check_precondition(
        ctx, 'annualization', bundle['annualization'], 'sqrt12',
        reason='The compiled Sharpe calculation multiplies by sqrt(12).',
    )
    check_precondition(
        ctx, 'risk_free_frequency', bundle['risk_free_frequency'], 'monthly',
        reason='The raw extracted risk-free rate is subtracted directly from monthly mean return.',
    )
    mean_return = bundle["mean_return"]
    volatility = bundle["volatility"]
    risk_free_rate = bundle["risk_free_rate"]
    result = (mean_return - risk_free_rate) / volatility * _ANNUALIZATION
    narrate(ctx, f"Monthly excess return={mean_return - risk_free_rate}, monthly volatility={volatility}; sqrt(12)-annualized Sharpe={result}.")
    return round(float(result), 2)
