import pandas as pd
import sys
import os
import json
from pathlib import Path
sys.path.append(os.getcwd())

from script.utils.xgb import fit_xgb_by_folds

current_path = Path(os.path.abspath(__file__)).parent

results = pd.DataFrame(columns=["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"])
best_parameters = list()
if os.path.exists(current_path / "best_parameters_xgb.json"):
    with open(current_path / "best_parameters_xgb.json", "r") as file:
        best_parameters.update(json.load(file))

if os.path.exists(current_path / "predictions_xgb.csv"):
    results = pd.read_csv(current_path / "predictions_xgb.csv")

for partition in range(10):
    if len(best_parameters) > partition:
        continue
    dataset = pd.read_csv(f"dataset/split_by_compound/compound_split_{partition}.csv")
    species_columns = pd.DataFrame({
        species: dataset["target_organism"].eq(species)
        for species in dataset["target_organism"].unique()
    })

    dataset = pd.concat([dataset, species_columns], axis=1)

    dataset_train = dataset[dataset.train].copy()
    dataset_test = dataset[~dataset.train].copy()
    print("======== PARTITION", partition, "=========")
    model = xgb_model = fit_xgb_by_folds(
        training_data=dataset_train,
        fold_column="kfold",
        features_start=6,
        output_column="pIC50",
        normalize_features=True,
        normalizer_start=768,
        normalizer_end=900,
        metric="max_rmse",
        organism_column="target_organism",
        balance_organisms=True
    )
    parameters = model.best_estimator_.get_params()
    best_parameters.append(parameters)

    test_features = dataset_test.iloc[:,6:].to_numpy()
    dataset_test["pred_pIC50"] = model.predict(test_features)
    dataset_test["split_number"] = partition
    dataset_test.rename(columns={"pIC50": "real_pIC50"}, inplace=True)
    results = pd.concat([
        results, dataset_test[["split_number", "target_organism", "curated_smiles", "real_pIC50", "pred_pIC50"]]
    ])

    results.to_csv(current_path / "predictions_xgb.csv")
    with open(current_path / "best_parameters_xgb.json", "w") as file:
        json.dump(best_parameters, file, indent=1)