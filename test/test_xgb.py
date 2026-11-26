import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from script.utils import xgb as module
from script.utils.metrics import max_rmse


@pytest.fixture
def dataset():
    # Unequal folds, interleaved organisms, and duplicate dataframe indices.
    return pd.DataFrame({
        "fold": ["z", "z", "a", "a", "z"],
        "organism": ["A", "B", "A", "B", "A"],
        "y": [0., 10., 2., 10., 4.],
        "x": [0., 10., 0., 10., 4.],
        "row_id": [0., 1., 2., 3., 4.],
    }, index=[8, 2, 8, 0, 9])


@pytest.fixture
def tiny_search(monkeypatch):
    monkeypatch.setattr(module, "N_ESTIMATORS", 4)
    monkeypatch.setattr(module, "EARLY_STOPPING_ROUNDS", 2)
    return tuple({key: [values[0]] for key, values in grid.items()}
                 for grid in module.PHASE_GRIDS)


def fit(dataset, tiny_search, **kwargs):
    return module.fit_xgb_by_folds(
        dataset, fold_column="fold", output_column="y", features_start="x",
        phase_grids=tiny_search, **kwargs,
    )


def test_pooled_score_and_early_stopping(dataset, monkeypatch):
    folds = [(np.array([2, 3]), np.array([0, 1, 4])),
             (np.array([0, 1, 4]), np.array([2, 3]))]
    features = dataset[["x", "row_id"]].to_numpy()
    prepared = [(features[train], features[valid]) for train, valid in folds]
    updates = []

    class Booster:
        def __init__(self, params, cache):
            self.train, self.valid = cache

        def update(self, train, iteration):
            assert set(train[:, 1]).isdisjoint(self.valid[:, 1])
            self.iteration = iteration
            updates.append(iteration)

        def predict(self, validation):
            # Best round is 2; the two subsequent rounds do not improve.
            return validation[:, 0] + (1. if self.iteration != 1 else 0.)

    monkeypatch.setattr(module.xgb, "Booster", Booster)
    monkeypatch.setattr(module, "N_ESTIMATORS", 20)
    monkeypatch.setattr(module, "EARLY_STOPPING_ROUNDS", 2)
    score, rounds = module._pooled_max_rmse_cv(
        {}, prepared, folds, dataset.y.to_numpy(), dataset.organism.to_numpy(),
    )
    # Pooled score is sqrt(0.5); averaging fold maxima would give 10.
    assert score == pytest.approx(np.sqrt(0.5))
    assert rounds == 2
    assert updates == [0, 0, 1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("metric", ["r2", "max_rmse"])
@pytest.mark.parametrize("balance", [False, True])
def test_real_training_and_refit(dataset, tiny_search, normalize, metric, balance):
    kwargs = {"metric": metric, "organism_column": "organism"} if metric == "max_rmse" else {}
    if balance:
        kwargs.update(balance_organisms=True, organism_column="organism")
    result = fit(dataset, tiny_search, normalize_features=normalize,
                 normalizer_start=0, normalizer_end=1, **kwargs)
    assert result.metric == metric
    assert result.balance_organisms == balance
    assert np.isfinite(result.best_score_)
    assert len(result.cv_results_) == 4
    assert 1 <= result.best_params_["n_estimators"] <= 4
    assert result.predict(dataset[["x", "row_id"]]).shape == (len(dataset),)
    if normalize:
        np.testing.assert_allclose(result.normalizer_.mean_, [dataset.x.mean()])
        transformed = dataset[["x", "row_id"]].to_numpy().copy()
        transformed[:, :1] = result.normalizer_.transform(transformed[:, :1])
        np.testing.assert_allclose(result.predict(dataset[["x", "row_id"]]),
                                   result.best_estimator_.predict(transformed))
    if metric == "max_rmse":
        # Independently train each winning fold using the public training API.
        predictions = np.empty(len(dataset))
        params = {k: v for k, v in result.best_params_.items() if k != "n_estimators"}
        params.update(nthread=1, seed=42)
        for label in dataset.fold.unique():
            train = dataset.fold.to_numpy() != label
            valid = ~train
            train_x = dataset.loc[train, ["x", "row_id"]].to_numpy().copy()
            valid_x = dataset.loc[valid, ["x", "row_id"]].to_numpy().copy()
            if normalize:
                scaler = StandardScaler()
                train_x[:, :1] = scaler.fit_transform(train_x[:, :1])
                valid_x[:, :1] = scaler.transform(valid_x[:, :1])
            weights = None
            if balance:
                groups = dataset.organism.to_numpy()[train]
                counts = pd.Series(groups).value_counts()
                weights = np.array([len(groups) / (len(counts) * counts[g]) for g in groups])
            booster = xgb.train(params, xgb.DMatrix(train_x, label=dataset.y.to_numpy()[train],
                                                   weight=weights),
                                num_boost_round=result.best_params_["n_estimators"])
            predictions[valid] = booster.predict(xgb.DMatrix(valid_x))
        assert result.best_score_ == pytest.approx(max_rmse(dataset.y, predictions, dataset.organism))
        assert result.cv_results_.iloc[-1]["CV max_rmse"] == result.best_score_
    else:
        assert result.cv_results_.iloc[-1]["CV R2"] == result.best_score_

    # Final refit uses full-training frequencies; predictions need no weights.
    final_x = dataset[["x", "row_id"]].to_numpy().copy()
    if normalize:
        final_x[:, :1] = StandardScaler().fit_transform(final_x[:, :1])
    final_weights = np.array([5 / 6, 5 / 4, 5 / 6, 5 / 4, 5 / 6]) if balance else None
    reference = xgb.XGBRegressor(**result.best_params_, n_jobs=1, random_state=42)
    reference.fit(final_x, dataset.y.to_numpy(), sample_weight=final_weights)
    np.testing.assert_allclose(result.predict(dataset[["x", "row_id"]]), reference.predict(final_x))


def test_selects_minimum_candidate(dataset, tiny_search, monkeypatch):
    grids = ({"learning_rate": [0.1, 0.2]}, *tiny_search[1:])

    def score(params, *args):
        return (0.25 if params["learning_rate"] == 0.2 else 0.75), 2

    monkeypatch.setattr(module, "_pooled_max_rmse_cv", score)
    result = fit(dataset, grids, metric="max_rmse", organism_column="organism")
    assert result.best_params_["learning_rate"] == 0.2
    assert result.best_params_["n_estimators"] == 2
    assert result.best_score_ == 0.25


@pytest.mark.parametrize("invalid,match", [
    ("missing_column", "organism_column"),
    ("missing_organism", "nonmissing organism"),
    ("missing_fold", "missing values"),
    ("one_fold", "at least two"),
    ("unknown_metric", "metric must"),
    ("nonfinite_target", "finite targets"),
])
def test_rejects_invalid_input(dataset, tiny_search, invalid, match):
    kwargs = dict(metric="max_rmse", organism_column="organism")
    if invalid == "missing_column":
        kwargs.pop("organism_column")
    elif invalid == "missing_organism":
        dataset.iloc[0, 1] = None
    elif invalid == "missing_fold":
        dataset.iloc[0, 0] = None
    elif invalid == "one_fold":
        dataset["fold"] = "only"
    elif invalid == "unknown_metric":
        kwargs["metric"] = "unknown"
    else:
        dataset.iloc[0, 2] = np.inf
    with pytest.raises(ValueError, match=match):
        fit(dataset, tiny_search, **kwargs)


def test_max_rmse_accepts_singleton_folds_and_constant_targets(dataset, tiny_search):
    dataset = dataset.iloc[:2].copy()
    dataset["fold"] = [0, 1]
    dataset["y"] = 1.
    result = fit(dataset, tiny_search, metric="max_rmse", organism_column="organism")
    assert result.best_score_ == pytest.approx(0.)
    with pytest.raises(ValueError, match="R² requires"):
        fit(dataset, tiny_search)


@pytest.mark.parametrize("metric", ["r2", "max_rmse"])
def test_weights_use_only_fold_training_rows(dataset, tiny_search, monkeypatch, metric):
    original_update = xgb.Booster.update
    seen = []

    def check_update(self, dtrain, iteration, *args, **kwargs):
        labels = dtrain.get_label()
        # y=10 identifies B. Counts differ between the two training folds.
        organisms = np.where(labels == 10, "B", "A")
        counts = pd.Series(organisms).value_counts()
        expected = [len(labels) / (len(counts) * counts[g]) for g in organisms]
        np.testing.assert_allclose(dtrain.get_weight(), expected)
        seen.append(len(labels))
        return original_update(self, dtrain, iteration, *args, **kwargs)

    monkeypatch.setattr(xgb.Booster, "update", check_update)
    fit(dataset, tiny_search, metric=metric, organism_column="organism", balance_organisms=True)
    assert set(seen) == {2, 3, 5}  # Both folds and the full-data refit.


@pytest.mark.parametrize("missing_labels", [False, True])
def test_balancing_requires_organisms(dataset, tiny_search, missing_labels):
    kwargs = dict(balance_organisms=True)
    if missing_labels:
        kwargs["organism_column"] = "organism"
        dataset.iloc[0, 1] = None
    with pytest.raises(ValueError, match="organism"):
        fit(dataset, tiny_search, **kwargs)
