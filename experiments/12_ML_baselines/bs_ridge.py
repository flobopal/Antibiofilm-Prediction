import numpy as np
import pandas as pd
import sys
import os
import json
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
sys.path.append(os.getcwd())
from script.utils.metrics import max_rmse, macro_r2
from script.utils.bs_utils import data_load, get_preprocessor, GridSearchOOF

current_path = Path(os.path.abspath(__file__)).parent

results = pd.DataFrame(columns=["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"])
best_parameters = list()
if os.path.exists(current_path / "best_parameters_ridge.json"):
    with open(current_path / "best_parameters_ridge.json", "r") as file:
        best_parameters.extend(json.load(file))

if os.path.exists(current_path / "ridge_predictions.csv"):
    results = pd.read_csv(current_path / "ridge_predictions.csv")

for partition in range(10):
    if len(best_parameters) > partition:
        continue
    print("======== PARTITION", partition, "=========")

    train, test = data_load(partition)
    preprocessor = get_preprocessor(train)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("ridge", Ridge())
    ])

    param_grid = {
        "ridge__alpha": np.logspace(-4,5,46),
        "preprocessor__transformer_weights": [
            {"species": s} for s in [0.1, 0.3, 1, 3, 10, 30, 100]
        ]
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

    grid.fit(train, train["pIC50"], train.target_organism, "ridge__sample_weight")
        
    parameters = grid.best_params_
    best_parameters.append(parameters)

    test["pred_pIC50"] = grid.predict(test)
    test["split_number"] = partition
    test.rename(columns={"pIC50": "real_pIC50"}, inplace=True)
    results = pd.concat([
        results, test[["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"]]
    ])

    results.to_csv(current_path / "ridge_predictions.csv")
    with open(current_path / "best_parameters_ridge.json", "w") as file:
        json.dump(best_parameters, file, indent=1)