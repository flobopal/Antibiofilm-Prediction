import pandas as pd
import sys
import os
import json
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
sys.path.append(os.getcwd())
from script.utils.metrics import max_rmse, macro_r2
from script.utils.bs_utils import data_load, get_preprocessor, GridSearchOOF

current_path = Path(os.path.abspath(__file__)).parent

results = pd.DataFrame(columns=["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"])
best_parameters = list()
if os.path.exists(current_path / "best_parameters_rf.json"):
    with open(current_path / "best_parameters_rf.json", "r") as file:
        best_parameters.extend(json.load(file))

if os.path.exists(current_path / "rf_predictions.csv"):
    results = pd.read_csv(current_path / "rf_predictions.csv")

for partition in range(10):
    if len(best_parameters) > partition:
        continue
    print("======== PARTITION", partition, "=========")

    train, test = data_load(partition)
    preprocessor = get_preprocessor(train)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("rf", RandomForestRegressor(
            criterion="squared_error",
            n_estimators=200,
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
        ))
    ])

    param_grid = {
        "rf__max_depth": [5, 10, 20, 40, None],
        "rf__min_samples_split": [2, 5, 10],
        "rf__min_samples_leaf": [1, 2, 5, 10],
        "rf__max_features": ["sqrt", "log2", 0.1, 0.3, 0.5, 1.0],
        "rf__max_samples": [0.6, 0.8, 1],
    }

    cv = PredefinedSplit(train.kfold.to_numpy())
    grid = GridSearchOOF(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=max_rmse,
        refit=True,
        direction = "minimize"
    )

    grid.fit(train, train["pIC50"], train.target_organism, "rf__sample_weight")
        
    parameters = grid.best_params_
    best_parameters.append(parameters)

    test["pred_pIC50"] = grid.predict(test)
    test["split_number"] = partition
    test.rename(columns={"pIC50": "real_pIC50"}, inplace=True)
    results = pd.concat([
        results, test[["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"]]
    ])

    results.to_csv(current_path / "rf_predictions.csv")
    with open(current_path / "best_parameters_rf.json", "w") as file:
        json.dump(best_parameters, file, indent=1)