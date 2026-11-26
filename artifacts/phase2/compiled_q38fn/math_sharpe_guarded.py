import math
from open_arc.primitives import extract, extract_bundle, invoke_tool, narrate, convert, check_precondition

def run_arc(ctx, query: str) -> float:
    # Define fields for extraction: parameters and preconditions
    fields = [
        # Parameters
        {
            "name": "mean_monthly_return_percent",
            "prompt": "Extract the mean monthly return expressed as a percentage from the query.",
            "type": "float"
        },
        {
            "name": "monthly_return_standard_deviation_percent",
            "prompt": "Extract the monthly return standard deviation expressed as a percentage from the query.",
            "type": "float"
        },
        {
            "name": "monthly_risk_free_rate_percent",
            "prompt": "Extract the monthly risk-free rate expressed as a percentage from the query.",
            "type": "float"
        },
        {
            "name": "annualization_factor",
            "prompt": "Extract the annualization factor or annualization convention specified in the query.",
            "type": "string",
            "allowed_values": ["sqrt(12)", "sqrt(252)", "sqrt(52)", "sqrt(4)"]
        },
        {
            "name": "rounding_decimals",
            "prompt": "Extract the number of decimal places to which the final answer should be rounded.",
            "type": "integer",
            "allowed_values": ["2", "1", "3", "4"]
        },
        # Preconditions
        {
            "name": "target_metric",
            "prompt": "Identify the target metric requested in the query.",
            "type": "string",
            "allowed_values": ["annualized_sharpe_ratio", "monthly_sharpe_ratio", "annualized_excess_return", "annualized_return"]
        },
        {
            "name": "return_period_basis",
            "prompt": "Identify the return observation period used for the mean return, standard deviation, and risk-free rate.",
            "type": "string",
            "allowed_values": ["monthly", "daily", "quarterly", "annual"]
        },
        {
            "name": "risk_free_rate_unit",
            "prompt": "Identify the unit or period basis of the risk-free rate used in the excess return calculation.",
            "type": "string",
            "allowed_values": ["same_period_monthly", "annualized_mixed", "daily", "quarterly"]
        },
        {
            "name": "excess_return_definition",
            "prompt": "Identify how excess return is defined in the query.",
            "type": "string",
            "allowed_values": ["mean_minus_risk_free", "total_return", "geometric_mean_minus_risk_free", "log_return_minus_risk_free"]
        },
        {
            "name": "volatility_measure",
            "prompt": "Identify the volatility or dispersion measure used in the denominator of the Sharpe ratio.",
            "type": "string",
            "allowed_values": ["standard_deviation", "variance", "downside_deviation", "beta"]
        },
        {
            "name": "input_value_basis",
            "prompt": "Identify whether the return and risk-free rate inputs are expressed as percentages or decimal fractions.",
            "type": "string",
            "allowed_values": ["percent", "decimal_fraction"]
        }
    ]

    # Extract all parameters and preconditions in one call
    bundle = extract_bundle(ctx, query, fields)

    # Validate preconditions
    check_precondition(ctx, "target_metric", bundle["target_metric"], "annualized_sharpe_ratio", reason="The seed logic computes a monthly Sharpe ratio and then annualizes it, so the requested metric must be the annualized Sharpe ratio rather than a monthly Sharpe ratio or an annualized return.")
    check_precondition(ctx, "return_period_basis", bundle["return_period_basis"], "monthly", reason="The formula uses monthly mean return, monthly standard deviation, and monthly risk-free rate, so the period basis must be monthly.")
    check_precondition(ctx, "annualization_factor", bundle["annualization_factor"], "sqrt(12)", reason="The seed logic annualizes a monthly Sharpe ratio using sqrt(12); using sqrt(252), sqrt(52), or sqrt(4) would correspond to daily, weekly, or quarterly annualization and would change the result.")
    check_precondition(ctx, "risk_free_rate_unit", bundle["risk_free_rate_unit"], "same_period_monthly", reason="The seed logic subtracts the monthly risk-free rate from the monthly mean return, so the risk-free rate must be expressed on the same monthly period basis.")
    check_precondition(ctx, "excess_return_definition", bundle["excess_return_definition"], "mean_minus_risk_free", reason="The seed logic computes excess return as mean monthly return minus monthly risk-free rate, not as total return, geometric mean excess return, or log-return excess return.")
    check_precondition(ctx, "volatility_measure", bundle["volatility_measure"], "standard_deviation", reason="The seed logic divides excess return by monthly return standard deviation; using variance, downside deviation, or beta would change the metric.")
    check_precondition(ctx, "input_value_basis", bundle["input_value_basis"], "percent", reason="The seed inputs are given as percent values, and the formula is consistent as long as all return and risk-free inputs use the same percent basis.")
    check_precondition(ctx, "rounding_decimals", str(bundle["rounding_decimals"]), "2", reason="The seed logic rounds the annualized Sharpe ratio to 2 decimal places; a different rounding precision would change the reported answer.")

    # Extract values from bundle
    mean_monthly_return_percent = bundle["mean_monthly_return_percent"]
    monthly_return_standard_deviation_percent = bundle["monthly_return_standard_deviation_percent"]
    monthly_risk_free_rate_percent = bundle["monthly_risk_free_rate_percent"]
    annualization_factor = bundle["annualization_factor"]
    rounding_decimals = int(bundle["rounding_decimals"])

    # Compute excess return
    excess_return_percent = mean_monthly_return_percent - monthly_risk_free_rate_percent

    # Compute monthly Sharpe ratio
    monthly_sharpe = excess_return_percent / monthly_return_standard_deviation_percent

    # Compute annualization multiplier
    if annualization_factor == "sqrt(12)":
        annualization_multiplier = math.sqrt(12)
    else:
        raise ValueError(f"Unsupported annualization factor: {annualization_factor}")

    # Compute annualized Sharpe ratio
    annualized_sharpe = monthly_sharpe * annualization_multiplier

    # Round answer
    answer = round(annualized_sharpe, rounding_decimals)

    # Narrate result
    narrate(ctx, f"Annualized Sharpe ratio: {answer}")

    return answer
