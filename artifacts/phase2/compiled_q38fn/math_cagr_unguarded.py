import math
from open_arc.primitives import extract_bundle, narrate

def run_arc(ctx, query: str) -> float:
    fields = [
        {
            "name": "beginning_value",
            "prompt": "Extract the initial or beginning value used for the growth calculation.",
            "type": "float"
        },
        {
            "name": "ending_value",
            "prompt": "Extract the final or ending value used for the growth calculation.",
            "type": "float"
        },
        {
            "name": "years",
            "prompt": "Extract the number of years over which the growth occurred.",
            "type": "integer"
        }
    ]
    
    params = extract_bundle(ctx, query, fields)
    
    beginning_value = params["beginning_value"]
    ending_value = params["ending_value"]
    years = params["years"]
    
    if beginning_value <= 0 or years <= 0:
        return 0.0
        
    cagr = (ending_value / beginning_value) ** (1 / years) - 1
    cagr_percent = round(cagr * 100, 2)
    
    narrate(ctx, f"The compound annual growth rate is {cagr_percent}%")
    
    return float(cagr_percent)
