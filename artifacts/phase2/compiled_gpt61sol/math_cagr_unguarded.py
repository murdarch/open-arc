"""Compute compound annual growth in percent from initial investment value, final value, and elapsed years. Unguarded seed compilation."""

from open_arc.primitives import extract_bundle, narrate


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
  'type': 'float'}]


def run_arc(ctx, query: str) -> float:
    bundle = extract_bundle(ctx, query, _FIELDS)
    initial_value = bundle["initial_value"]
    ending_value = bundle["ending_value"]
    horizon_count = bundle["horizon_count"]
    result = ((ending_value / initial_value) ** (1.0 / horizon_count) - 1.0) * 100.0
    narrate(ctx, f"CAGR: initial={initial_value}, ending={ending_value}, years={horizon_count}; annual growth={result}%.")
    return round(float(result), 2)
