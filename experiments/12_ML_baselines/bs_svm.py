import pandas as pd
import sys
import os
import json
from pathlib import Path
from sklearn.svm import SVR
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
sys.path.append(os.getcwd())
from script.utils.metrics import max_rmse
from script.utils.bs_utils import data_load, get_preprocessor, GridSearchOOF

current_path = Path(os.path.abspath(__file__)).parent

results = pd.DataFrame(columns=["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"])
best_parameters = list()
if os.path.exists(current_path / "best_parameters_svm.json"):
    with open(current_path / "best_parameters_svm.json", "r") as file:
        best_parameters.extend(json.load(file))

if os.path.exists(current_path / "svm_predictions.csv"):
    results = pd.read_csv(current_path / "svm_predictions.csv")

for partition in range(10):
    if len(best_parameters) > partition:
        continue
    print("======== PARTITION", partition, "=========")

    train, test = data_load(partition)
    preprocessor = get_preprocessor(train)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("svr", SVR(kernel="rbf"))
    ])

    param_grid = {
        "svr__C": [0.1, 1, 10, 100, 1000],
        "svr__gamma": ["scale", 1e-5, 1e-4, 1e-3, 1e-2],
        "svr__epsilon": [0.05, 0.1, 0.2, 0.5],
        "preprocessor__transformer_weights": [
            {"species": s} for s in [1, 10, 30, 100]
        ]
    }

    cv = PredefinedSplit(train.kfold.to_numpy())
    grid = GridSearchOOF(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=max_rmse,
        refit=True
    )

    grid.fit(train, train["pIC50"], train.target_organism, "svr__sample_weight")
        
    parameters = grid.best_params_
    best_parameters.append(parameters)

    test["pred_pIC50"] = grid.predict(test)
    test["split_number"] = partition
    test.rename(columns={"pIC50": "real_pIC50"}, inplace=True)
    results = pd.concat([
        results, test[["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"]]
    ])

    results.to_csv(current_path / "svm_predictions.csv")
    with open(current_path / "best_parameters_svm.json", "w") as file:
        json.dump(best_parameters, file, indent=1)