import math
from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition

def run_arc(ctx, query: str) -> float:
    # Define fields for extraction: parameters and preconditions
    fields = [
        {
            "name": "beginning_value",
            "prompt": "Extract the beginning value from the query as a numeric float.",
            "type": "float"
        },
        {
            "name": "ending_value",
            "prompt": "Extract the ending value from the query as a numeric float.",
            "type": "float"
        },
        {
            "name": "years",
            "prompt": "Extract the number of years from the query as an integer.",
            "type": "integer"
        },
        {
            "name": "metric_identity",
            "prompt": "Identify the requested metric from the query text.",
            "type": "string",
            "allowed_values": ["cagr", "total_return", "average_annual_return", "growth_ratio"]
        },
        {
            "name": "return_convention",
            "prompt": "Determine whether the requested return is annualized or cumulative/unannualized from the query text.",
            "type": "string",
            "allowed_values": ["annualized_cagr", "cumulative_unannualized", "simple_average_growth", "total_return"]
        },
        {
            "name": "horizon_time_unit",
            "prompt": "Identify the time unit used for the growth horizon from the query text.",
            "type": "string",
            "allowed_values": ["years", "months", "quarters", "days"]
        },
        {
            "name": "output_unit",
            "prompt": "Determine whether the final answer should be returned as a percentage or a decimal from the query text.",
            "type": "string",
            "allowed_values": ["percent", "decimal"]
        },
        {
            "name": "rounding_precision",
            "prompt": "Identify the requested rounding precision from the query text.",
            "type": "string",
            "allowed_values": ["2_decimal_places", "4_decimal_places", "integer", "unrounded"]
        }
    ]

    # Extract all parameters and preconditions in one call
    bundle = extract_bundle(ctx, query, fields)

    # Check preconditions
    check_precondition(ctx, "metric_identity", bundle["metric_identity"], "cagr", reason="The query asks for compound annual growth rate, not total return or a simple growth ratio.")
    check_precondition(ctx, "return_convention", bundle["return_convention"], "annualized_cagr", reason="The formula raises the growth ratio to the power of 1/years and subtracts 1, which is the annualized CAGR convention.")
    check_precondition(ctx, "horizon_time_unit", bundle["horizon_time_unit"], "years", reason="The input horizon is expressed in years and the exponent uses 1/years.")
    check_precondition(ctx, "output_unit", bundle["output_unit"], "percent", reason="The compiled logic multiplies the decimal CAGR by 100 before returning the result.")
    check_precondition(ctx, "rounding_precision", bundle["rounding_precision"], "2_decimal_places", reason="The compiled logic rounds the percentage CAGR to two decimal places.")

    # Extract values
    beginning_value = bundle["beginning_value"]
    ending_value = bundle["ending_value"]
    years = bundle["years"]

    # Compute CAGR
    growth_ratio = ending_value / beginning_value
    cagr_decimal = growth_ratio ** (1.0 / years) - 1.0
    cagr_percent = cagr_decimal * 100.0
    cagr_percent_rounded = round(cagr_percent, 2)

    # Narrate result
    narrate(ctx, f"From {beginning_value} to {ending_value} over {years} years, CAGR is {cagr_percent_rounded}%.")

    return cagr_percent_rounded
