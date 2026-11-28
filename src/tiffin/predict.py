"""Predict holdout_features.csv with the champion model (models/model.joblib).

Run:  python -m src.tiffin.predict
"""

from pathlib import Path

import joblib
import pandas as pd

from src.tiffin.config import load_params


def main() -> None:
    p = load_params()
    feats = p["audit"]["numeric_features"] + p["audit"]["categorical_features"]
    holdout = pd.read_csv(p["data"]["raw_holdout_path"])
    model = joblib.load(p["tracking"]["model_path"])
    out = pd.DataFrame({"record_id": holdout["record_id"],
                        "prediction": model.predict(holdout[feats])})
    path = Path(p["monitoring"]["holdout_predictions_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"wrote {path} with {len(out)} rows; "
          f"min={out.prediction.min():.1f} max={out.prediction.max():.1f}")


if __name__ == "__main__":
    main()
