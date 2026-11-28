"""Stage 4: drift (PSI), v1 MAE per zone, retrain v2, apply the promotion rule,
and write the monitoring part of findings.yaml.

Run on the SAME computer that ran `python -m src.tiffin.train` (it needs mlruns/):
    python -m src.tiffin.retrain
"""

import shutil
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.base import clone

from src.tiffin.clean import clean_train
from src.tiffin.config import load_params
from src.tiffin.monitor import mae, mae_by_group, psi_table, should_promote
from src.tiffin.utils import get_file_sha256


def load_v1(p):
    """v1 = registered version 1. Falls back to models/model.joblib if mlruns/ is missing."""
    t, m = p["tracking"], p["monitoring"]
    try:
        return mlflow.sklearn.load_model(
            f"models:/{t['registered_model_name']}/{m['v1_model_version']}")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not load v1 from the registry ({exc.__class__.__name__}); "
              f"using {t['model_path']} instead.")
        return joblib.load(t["model_path"])


def update_findings(path: str, tracking: dict, monitoring: dict) -> None:
    f = Path(path)
    if not f.exists():
        return
    data = yaml.safe_load(f.read_text(encoding="utf-8"))
    data["tracking"].update(tracking)
    data["monitoring"] = monitoring
    f.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("updated", path)


def main() -> None:
    p = load_params()
    a, t, m = p["audit"], p["tracking"], p["monitoring"]
    target, group = a["target_column"], a["group_column"]
    num, cat = a["numeric_features"], a["categorical_features"]
    feats = num + cat

    mlflow.set_tracking_uri(t["uri"])
    mlflow.set_experiment(t["experiment_name"])
    client = MlflowClient()
    if len(client.search_model_versions(f"name='{t['registered_model_name']}'")) >= 2:
        raise SystemExit(
            "Version 2 already exists, so retrain was already done. To redo it, delete "
            "mlflow.db and mlruns, run `python -m src.tiffin.train`, then this again.")

    raw_path = p["data"]["raw_train_path"]
    sha = get_file_sha256(raw_path)
    train = clean_train(pd.read_csv(raw_path), p)
    later = pd.read_csv(p["data"]["raw_later_path"]).sort_values(a["date_column"]).reset_index(drop=True)

    # 1. drift: PSI per numeric column, cleaned train vs later
    psi_vals = psi_table(train, later, num, m["psi_bins"])
    most_drifted = max(psi_vals, key=psi_vals.get)

    # 2. v1 MAE on later, per route_zone
    v1 = load_v1(p)
    mae_group = mae_by_group(later, v1.predict(later[feats]), group, target)
    worst = max(mae_group, key=mae_group.get)

    # 3. retrain v2 on train + first 70% of later; compare on last 30%
    cut = int(len(later) * m["later_train_fraction"])
    later_fit, later_check = later.iloc[:cut], later.iloc[cut:]
    v2_train = pd.concat([train[feats + [target]], later_fit[feats + [target]]], ignore_index=True)
    v2 = clone(v1).fit(v2_train[feats], v2_train[target])
    mae_v1 = mae(later_check[target], v1.predict(later_check[feats]))
    mae_v2 = mae(later_check[target], v2.predict(later_check[feats]))
    promote = should_promote(mae_v1, mae_v2, m["promote_min_improvement"])
    decision = "promote" if promote else "keep"
    improvement = (mae_v1 - mae_v2) / mae_v1 * 100

    # 4. log v2, always register it as version 2, move @champion only if promoted
    with mlflow.start_run(run_name="v2_retrain"):
        mlflow.log_param("data_sha256", sha)
        mlflow.log_param("stage", "v2_retrain")
        mlflow.log_param("n_train_rows", len(v2_train))
        mlflow.log_metric("mae_check_v1", mae_v1)
        mlflow.log_metric("mae_check_v2", mae_v2)
        mlflow.log_metric("mae_improvement_pct", improvement)
        mlflow.set_tag("decision", decision)
        info = mlflow.sklearn.log_model(v2, name="model", serialization_format="cloudpickle")
    mv = mlflow.register_model(info.model_uri, t["registered_model_name"])
    joblib.dump(v2, m["v2_model_path"])

    champion_version = int(m["v1_model_version"])
    if promote:
        client.set_registered_model_alias(t["registered_model_name"], t["champion_alias"], mv.version)
        shutil.copyfile(m["v2_model_path"], t["model_path"])  # the API loads this file
        champion_version = int(mv.version)

    monitoring = {
        "psi": psi_vals,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_group,
        "worst_served_group": worst,
        "mae_v1_on_check": round(mae_v1, 4),
        "mae_v2_on_check": round(mae_v2, 4),
        "decision": decision,
    }
    tracking = {
        "experiment_name": t["experiment_name"],
        "best_run_id": client.get_model_version(
            t["registered_model_name"], str(m["v1_model_version"])).run_id,  # v1's run
        "registered_model_name": t["registered_model_name"],
        "champion_version": champion_version,
    }
    for path in (p["data"]["findings_path"], p["data"]["reports_path"]):
        update_findings(path, tracking, monitoring)

    print("\nPSI:", psi_vals)
    print("most drifted:", most_drifted)
    print("v1 MAE per zone on later:", mae_group, "-> worst:", worst)
    print(f"check set ({len(later_check)} rows): v1 MAE={mae_v1:.3f}  v2 MAE={mae_v2:.3f}  "
          f"improvement={improvement:.1f}%  (need >= {m['promote_min_improvement']*100:.0f}%)")
    print("DECISION:", decision.upper(), "| @champion is now version", champion_version)


if __name__ == "__main__":
    main()
