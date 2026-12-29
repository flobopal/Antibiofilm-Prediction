import pandas as pd
import sys
import os
import json
from pathlib import Path
from collections import defaultdict
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
sys.path.append(os.getcwd())
from script.utils.bs_utils import get_preprocessor

current_path = Path(os.path.abspath(__file__)).parent

results = pd.DataFrame(columns=["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"])
best_parameters = defaultdict(list)
if os.path.exists(current_path / "best_parameters.json"):
    with open(current_path / "best_parameters.json", "r") as file:
        best_parameters.update(json.load(file))

for partition in range(10):
    dataset = pd.read_csv(f"dataset/split_by_compound/compound_split_{partition}.csv", index_col=0)
    for species in dataset.target_organism.unique():
        if len(best_parameters[species]) >= partition+1:
            continue
        subdata = dataset[dataset.target_organism.eq(species)]
        subdata_train = subdata[subdata.train].copy()
        subdata_test = subdata[~subdata.train].copy()
        print("========", species.upper(), "=========")
        model = Pipeline([
            ("preprocessor", get_preprocessor(subdata_train, include_species=False)),
            ("svr", SVR())
        ])
        cv = PredefinedSplit(subdata_train.kfold.to_numpy())

        param_grid = {
            "svr__C": [0.1, 1, 10, 100, 1000],
            "svr__gamma": ["scale", 1e-5, 1e-4, 1e-3, 1e-2],
            "svr__epsilon": [0.05, 0.1, 0.2, 0.5]
        }
        grid = GridSearchCV(model, param_grid, scoring="r2", cv=cv, verbose=2)
        grid.fit(subdata_train, subdata_train["pIC50"])
        parameters = grid.best_params_
        best_parameters[species].append(parameters)

        subdata_test["pred_pIC50"] = grid.predict(subdata_test)
        subdata_test["split_number"] = partition
        subdata_test.rename(columns={"pIC50": "real_pIC50"}, inplace=True)
        results = pd.concat([
            results, subdata_test[["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"]]
        ])

        results.to_csv(current_path / "predictions.csv")
        with open(current_path / "best_parameters.json", "w") as file:
            json.dump(best_parameters, file, indent=1)