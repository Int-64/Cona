from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastmcp import FastMCP

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "lightgbm_yield_model.joblib"
ALPHAS = (0.05, 0.50, 0.95)
FEATURES = {
    "2y_yield": 4.704,
    "5y_yield": 4.742,
    "10y_yield": 4.934,
    "30y_yield": 5.323,
    "10y_inf": 2.73,
    "inflation": 4.934 - 2.73,
    "10y_std_60d": 0.154068,
    "change_20d": -0.09,
}

mcp = FastMCP("Cona")


@mcp.tool()
def predict_yield() -> list[dict[str, int | float]]:
    """Return 5th, 50th, and 95th percentile US 10-year Treasury yields (%) for
    the next 90 business days using the server's fixed market inputs.
    """
    artifact = joblib.load(MODEL_PATH)
    horizons = np.arange(1, 91)
    inputs = pd.DataFrame([FEATURES] * len(horizons)).assign(horizon=horizons)
    inputs = inputs[artifact["feature_columns"]]

    raw05, raw50, raw95 = (
        artifact["models"][alpha].predict(inputs) for alpha in ALPHAS
    )
    scale = np.sqrt(horizons)
    median = FEATURES["10y_yield"] + scale * raw50
    lower_width = np.maximum.accumulate(scale * np.maximum(raw50 - raw05, 0))
    upper_width = np.maximum.accumulate(scale * np.maximum(raw95 - raw50, 0))

    return pd.DataFrame({
        "horizon": horizons,
        "q05": median - lower_width,
        "q50": median,
        "q95": median + upper_width,
    }).to_dict(orient="records")


if __name__ == "__main__":
    mcp.run(transport="stdio")
