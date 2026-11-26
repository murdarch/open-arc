"""Compute compound annual growth in percent from initial investment value, final value, and elapsed years. Guarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate, check_precondition


_FIELDS = [{'name': 'initial_value',
  'prompt': 'Extract the initial investment or portfolio value as a number, in the units stated in '
            'the query.',
  'type': 'float'},
 {'name': 'ending_value',
  'prompt': 'Extract the ending investment or portfolio value as a number, using the same value '
            'units as the initial value.',
  'type': 'float'},
 {'name': 'horizon_count',
  'prompt': 'Extract the numeric elapsed investment duration as stated; return the count without '
            'converting its time unit.',
  'type': 'float'},
 {'name': 'return_convention',
  'prompt': 'Classify the requested return: compound ANNUAL growth rate or CAGR is '
            'annualized_cagr; a total holding-period change is cumulative_unannualized; an '
            'arithmetic average is arithmetic_average.',
  'type': 'string',
  'allowed_values': ['annualized_cagr', 'cumulative_unannualized', 'arithmetic_average']},
 {'name': 'horizon_unit',
  'prompt': 'Identify the unit attached to the investment duration as written: years, months, or '
            'days.',
  'type': 'string',
  'allowed_values': ['years', 'months', 'days']},
 {'name': 'output_unit',
  'prompt': 'Classify the requested growth-rate output unit: percent if expressed in percent or '
            'percentage; decimal for an unscaled fractional rate.',
  'type': 'string',
  'allowed_values': ['percent', 'decimal']}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    check_precondition(
        ctx, 'return_convention', bundle['return_convention'], 'annualized_cagr',
        reason='The nth-root formula computes a geometric annual growth rate, not cumulative or arithmetic growth.',
    )
    check_precondition(
        ctx, 'horizon_unit', bundle['horizon_unit'], 'years',
        reason='The exponent uses the stated duration directly as a count of years.',
    )
    check_precondition(
        ctx, 'output_unit', bundle['output_unit'], 'percent',
        reason='The compiled result multiplies the fractional rate by 100.',
    )
    initial_value = bundle["initial_value"]
    ending_value = bundle["ending_value"]
    horizon_count = bundle["horizon_count"]
    result = ((ending_value / initial_value) ** (1.0 / horizon_count) - 1.0) * 100.0
    narrate(ctx, f"CAGR: initial={initial_value}, ending={ending_value}, years={horizon_count}; annual growth={result}%.")
    return round(float(result), 2)
