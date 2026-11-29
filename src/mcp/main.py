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
    return forecast_yield(artifact)


def forecast_yield(artifact: dict) -> list[dict[str, int | float]]:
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


@mcp.tool()
def explain_yield(horizon: int = 30, quantile: float = 0.50) -> dict:
    """Explain q05, q50, or q95 for one horizon from 1 to 90 business days.
    Pass quantile as 0.05, 0.50, or 0.95. SHAP contributions and the separate
    prediction interval adjustment are in percentage points.
    """
    if not 1 <= horizon <= 90:
        raise ValueError("horizon must be between 1 and 90 business days")
    if quantile not in ALPHAS:
        raise ValueError("quantile must be 0.05, 0.50, or 0.95")

    artifact = joblib.load(MODEL_PATH)
    inputs = pd.DataFrame([{**FEATURES, "horizon": horizon}])
    inputs = inputs[artifact["feature_columns"]]
    model = artifact["models"][quantile]
    shap_values = model.predict(inputs, pred_contrib=True)[0]

    scale = np.sqrt(horizon)
    # Apply the same yield reconstruction as predict_yield at this horizon.
    base_yield = float(FEATURES["10y_yield"] + scale * shap_values[-1])
    contributions = [
        {
            "feature": feature,
            "input_value": inputs[feature].iloc[0].item(),
            "shap_pp": float(scale * value),
        }
        for feature, value in zip(inputs.columns, shap_values[:-1], strict=True)
    ]
    contributions.sort(key=lambda item: abs(item["shap_pp"]), reverse=True)

    unadjusted_yield = base_yield + sum(item["shap_pp"] for item in contributions)
    column = {0.05: "q05", 0.50: "q50", 0.95: "q95"}[quantile]
    final_yield = forecast_yield(artifact)[horizon - 1][column]

    return {
        "horizon": horizon,
        "quantile": quantile,
        "base_yield_pct": base_yield,
        "predicted_yield_pct": final_yield,
        "interval_adjustment_pp": final_yield - unadjusted_yield if quantile != 0.50 else 0.0,
        "contributions": contributions,
    }


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8000,
        path="/mcp"
    )
