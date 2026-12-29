from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from tqdm import tqdm

def data_load(partition = 0, split="compound"):
    dataset = pd.read_csv(f"dataset/split_by_{split}/{split}_split_{partition}.csv", index_col=0)
    species_encoding = pd.DataFrame({
        species: dataset["target_organism"].eq(species)
        for species in dataset["target_organism"].unique()
    })

    dataset = pd.concat([dataset, species_encoding], axis=1)

    dataset_train = dataset[dataset.train].copy()
    dataset_test = dataset[~dataset.train].copy()

    return dataset_train, dataset_test

def get_preprocessor(dataset: pd.DataFrame, include_species = True):

    molformer_columns = dataset.columns[5:773].to_list()
    descriptors_columns = dataset.columns[773:905].to_list()
    fingerprints_columns = dataset.columns[905:-8].to_list()
    transformers=[
        ("molformer", "passthrough", molformer_columns),
        ("descriptors", StandardScaler(), descriptors_columns),
        ("fingerprints", "passthrough", fingerprints_columns)
    ]
    if include_species:
        species_columns = dataset.columns[-8:].to_list()
        transformers.append(("species", "passthrough", species_columns))
    return ColumnTransformer(transformers=transformers)

class GridSearchOOF:

    def __init__(
        self,
        estimator,
        param_grid,
        cv,
        scoring,
        refit=True,
        direction: Literal["maximize", "minimize"] = "minimize"
    ):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.refit = refit
        self.direction = direction

    @staticmethod
    def get_weights(species):
        counts = species.value_counts()
        return species.map(
            len(species) / (len(counts) * counts)
        ).to_numpy()

    def fit(self, X, y, species, weight_param="sample_weight"):

        y = np.asarray(y)
        species = pd.Series(species).reset_index(drop=True)

        self.best_score_ = np.inf if self.direction == "minimize" else -np.inf
        self.best_params_ = None

        results = []

        splits = list(self.cv.split(X, y))

        for params in tqdm(ParameterGrid(self.param_grid)):

            oof = np.full(len(y), np.nan)

            for idx_train, idx_val in splits:

                model = clone(self.estimator)
                model.set_params(**params)

                weights = self.get_weights(
                    species.iloc[idx_train]
                )

                model.fit(
                    X.iloc[idx_train],
                    y[idx_train],
                    **{weight_param: weights}
                )

                oof[idx_val] = model.predict(
                    X.iloc[idx_val]
                )

            score = self.scoring(y, oof, species)

            results.append({
                **params,
                "score": score
            })
            is_better = (
                score < self.best_score_ if self.direction == "minimize"
                else score > self.best_score_
            )
            if is_better:
                self.best_score_ = score
                self.best_params_ = params
                self.best_oof_ = oof.copy()

        self.cv_results_ = pd.DataFrame(results)

        if self.refit:

            self.best_estimator_ = clone(self.estimator)
            self.best_estimator_.set_params(
                **self.best_params_
            )

            self.best_estimator_.fit(
                X,
                y,
                **{
                    weight_param: self.get_weights(species)
                }
            )

        return self

    def predict(self, X):
        return self.best_estimator_.predict(X)