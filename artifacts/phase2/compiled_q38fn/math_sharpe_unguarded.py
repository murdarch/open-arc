import math
from open_arc.primitives import extract_bundle, narrate

def run_arc(ctx, query: str) -> float:
    fields = [
        {
            "name": "mean_monthly_return_percent",
            "prompt": "Extract the mean monthly return expressed as a percentage.",
            "type": "float"
        },
        {
            "name": "monthly_return_standard_deviation_percent",
            "prompt": "Extract the standard deviation of monthly returns expressed as a percentage.",
            "type": "float"
        },
        {
            "name": "monthly_risk_free_rate_percent",
            "prompt": "Extract the monthly risk-free rate expressed as a percentage.",
            "type": "float"
        },
        {
            "name": "annualization_factor",
            "prompt": "Extract the annualization factor or expression used to annualize the monthly Sharpe ratio, such as sqrt(12), 12, or another multiplier.",
            "type": "string"
        },
        {
            "name": "rounding_decimals",
            "prompt": "Extract the number of decimal places to which the final annualized Sharpe ratio should be rounded.",
            "type": "integer"
        }
    ]
    
    params = extract_bundle(ctx, query, fields)
    
    mean_monthly_return = params["mean_monthly_return_percent"]
    std_dev_monthly = params["monthly_return_standard_deviation_percent"]
    risk_free_rate = params["monthly_risk_free_rate_percent"]
    ann_factor_str = params["annualization_factor"]
    rounding_decimals = params["rounding_decimals"]
    
    # Resolve annualization factor
    if "sqrt(12)" in ann_factor_str:
        annualization_value = math.sqrt(12)
    elif ann_factor_str == "12":
        annualization_value = 12.0
    else:
        # Fallback or try to parse if it's a number
        try:
            annualization_value = float(ann_factor_str)
        except ValueError:
            annualization_value = 1.0
            
    # Compute monthly excess return
    monthly_excess_return = mean_monthly_return - risk_free_rate
    
    # Compute monthly Sharpe ratio
    if std_dev_monthly == 0:
        monthly_sharpe = 0.0
    else:
        monthly_sharpe = monthly_excess_return / std_dev_monthly
        
    # Annualize
    annualized_sharpe = monthly_sharpe * annualization_value
    
    # Round
    result = round(annualized_sharpe, rounding_decimals)
    
    narrate(ctx, f"Annualized Sharpe ratio = {result}")
    
    return float(result)
