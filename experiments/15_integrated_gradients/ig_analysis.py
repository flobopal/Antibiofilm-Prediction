"""Publication outputs for the agreed species-conditioned Integrated Gradients analyses.

The notebook is the entry point. No experiment runs when this module is imported.
All attribution arrays use (unique test molecule, species, molecular feature).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from itertools import combinations
from typing import Callable
import hashlib
import importlib.metadata
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns

EPSILONS = (0.0, 1e-5, 1e-4, 1e-3)
BLOCKS = ("MolFormer", "Descriptors", "Fragments")
TABLE_KEYS = {
    "features": ["feature", "block"],
    "species_features": ["species", "feature", "block"],
    "blocks": ["block"],
    "species_blocks": ["species", "block"],
    "spearman": ["block", "epsilon"],
    "pairwise": ["species_a", "species_b", "feature", "epsilon"],
    "convergence": ["species"],
}


@dataclass(frozen=True)
class Config:
    partitions: tuple[int, ...] = tuple(range(10))
    n_steps: int = 200
    molecule_batch: int = 32
    integration_batch_multiplier: int = 4
    epsilon: float = 1e-4
    epsilons: tuple[float, ...] = EPSILONS
    top_k: int = 20
    pairwise_feature: str = "VSA_EState9"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 2026
    delta_atol: float = 1e-3
    delta_rtol: float = 1e-2
    force_recompute: bool = False

    def __post_init__(self):
        if not self.partitions or len(set(self.partitions)) != len(self.partitions):
            raise ValueError("Partition identifiers must be nonempty and unique.")
        if min(self.n_steps, self.molecule_batch, self.integration_batch_multiplier, self.top_k) <= 0:
            raise ValueError("Integration and plotting sizes must be positive.")
        if self.epsilon not in self.epsilons or any(e < 0 for e in self.epsilons):
            raise ValueError("Include the main nonnegative epsilon in epsilons.")


def block_indices(d):
    if d <= 900:
        raise ValueError("Expected all three molecular blocks, with D > 900.")
    return {"MolFormer": np.arange(768), "Descriptors": np.arange(768, 900),
            "Fragments": np.arange(900, d)}


def safe_divide(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or len(np.unique(x[mask])) < 2 or len(np.unique(y[mask])) < 2:
        return np.nan, np.nan, n
    rho, p = spearmanr(x[mask], y[mask])
    return float(rho), float(p), n


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_hash(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "captum", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn")}


def dense_encoding(encoder, species):
    encoded = encoder.transform(np.asarray(species, dtype=object).reshape(-1, 1))
    result = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)
    if result.shape != (len(species), 8) or not np.isfinite(result).all():
        raise ValueError("Expected an eight-column organism encoding.")
    if not np.all((result == 0) | (result == 1)) or not np.all(result.sum(axis=1) == 1):
        raise ValueError("Every organism must map to exactly one trained category.")
    return result.astype(np.float32)


def unique_rows(X, ids):
    """Deduplicate chemical IDs without weighting by repeated measurements/species."""
    X, ids = np.asarray(X), np.asarray(ids)
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all():
        raise ValueError("Molecular inputs must be a nonempty finite matrix.")
    if ids.shape != (len(X),) or pd.isna(ids).any():
        raise ValueError("Chemical IDs must be present and row-aligned.")
    if not all(isinstance(v, str) and v.strip() for v in ids):
        raise ValueError("Chemical IDs must be nonempty strings.")
    first, keep = {}, []
    for i, identifier in enumerate(ids):
        if identifier in first:
            if not np.allclose(X[i], X[first[identifier]], atol=1e-7, rtol=1e-6):
                raise ValueError(f"Inconsistent molecular vectors for {identifier!r}.")
        else:
            first[identifier] = i
            keep.append(i)
    return X[keep].astype(np.float32), ids[keep].astype(str)


class Project:
    """Bridge to the inspected repository and the user's original loading functions."""

    def __init__(self, root, get_files: Callable, get_model: Callable, get_dataset: Callable):
        self.root = Path(root).resolve()
        self.get_files, self.get_model, self.get_dataset = get_files, get_model, get_dataset

    def csv_path(self, partition):
        return self.root / "dataset/split_by_compound" / f"compound_split_{partition}.csv"

    def folder(self, architecture, partition, species=None):
        relative = {"film": "01_model", "concatenation": "04_no_film", "specific": "06_model_by_species"}[architecture]
        folder = self.root / "experiments" / relative
        if architecture == "specific":
            if species is None:
                raise ValueError("A species is required for a species-specific model.")
            folder = folder / species
        return folder / f"split_{partition}"

    def schema(self, partition=0):
        files = self.get_files(partition)
        for p in files:
            if not Path(p).is_file():
                raise FileNotFoundError(f"Missing trained artifact: {p}")
        encoder = joblib.load(files[1])
        species = list(map(str, encoder.categories_[0]))
        if len(species) != 8 or len(set(species)) != 8:
            raise ValueError("Exactly eight trained species are required.")
        columns = list(pd.read_csv(self.csv_path(partition), nrows=0).columns)
        raw_names = columns[6:]
        if len(raw_names) <= 900 or len(set(raw_names)) != len(raw_names):
            raise ValueError("Invalid molecular feature schema.")
        names = [f"MolFormer_{i}" for i in range(768)] + raw_names[768:]
        if len(set(names)) != len(names):
            raise ValueError("Display feature names must be unique.")
        return species, names, raw_names

    def prepare(self, partition, species, names, raw_names):
        # Checking existence prevents data_load from fitting missing preprocessors on test.
        for path in self.get_files(partition):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Missing trained artifact: {path}")
        df = pd.read_csv(self.csv_path(partition))
        if list(df.columns[6:]) != list(raw_names):
            raise ValueError(f"Feature order differs in partition {partition}.")
        if df[["curated_smiles", "target_organism", "train"]].isna().any().any():
            raise ValueError("Missing molecule, organism or split metadata.")
        if set(df.train.astype(str)) != {"True", "False"}:
            raise ValueError("The train column must contain both True and False.")
        encoder = joblib.load(self.get_files(partition)[1])
        if set(encoder.categories_[0]) != set(species):
            raise ValueError("Trained species differ between partitions.")
        if not set(df.target_organism) <= set(species):
            raise ValueError("Dataset includes an untrained organism.")
        scaler = joblib.load(self.get_files(partition)[2])
        outputs, coverage = {}, []
        for train in (True, False):
            subset = df.loc[df.train.astype(str).eq(str(train))]
            X, organism, y = self.get_dataset(partition, train=train)
            if not all(torch.is_tensor(v) for v in (X, organism, y)):
                raise TypeError("Expected data_load to return (Xd, Xp, y) tensors.")
            x = X.detach().cpu().numpy()
            expected = subset.iloc[:, 6:].to_numpy(dtype=np.float64)
            expected[:, 768:900] = scaler.transform(expected[:, 768:900])
            np.testing.assert_allclose(x, expected.astype(np.float32), rtol=1e-6, atol=1e-7,
                                       err_msg="Dataset rows/preprocessing do not match CSV metadata.")
            np.testing.assert_allclose(organism.detach().cpu().numpy(), dense_encoding(encoder, subset.target_organism))
            np.testing.assert_allclose(y.detach().cpu().numpy().reshape(-1), subset.pIC50.to_numpy(), rtol=1e-5, atol=1e-6)
            xu, ids = unique_rows(x, subset.curated_smiles.to_numpy())
            key = "train" if train else "test"
            outputs[f"X_{key}"], outputs[f"ids_{key}"] = xu, ids
            for s in species:
                rows = subset.loc[subset.target_organism.eq(s)]
                coverage.append(dict(split=key, species=s, observed_rows=len(rows),
                                     observed_unique_molecules=rows.curated_smiles.nunique(),
                                     all_unique_molecules=len(ids)))
            del X, organism, y
        if set(outputs["ids_train"]) & set(outputs["ids_test"]):
            raise ValueError("Train and test share chemical identifiers.")
        outputs.update(species=np.asarray(species, str), names=np.asarray(names, str),
                       baseline=outputs["X_train"].mean(axis=0, dtype=np.float64).astype(np.float32),
                       coverage=pd.DataFrame(coverage))
        return outputs

    def artifact_paths(self, architecture, partition, species):
        paths = list(self.get_files(partition))  # Common coordinates and baseline provenance.
        if architecture != "film":
            for s in (species if architecture == "specific" else [None]):
                folder = self.folder(architecture, partition, s)
                paths += [folder / "antibiofilm_model.pth", folder / "normalizer.pkl"]
                if architecture == "concatenation":
                    paths.append(folder / "encoder.pkl")
        for p in paths:
            if not Path(p).is_file():
                raise FileNotFoundError(p)
        return list(dict.fromkeys(Path(p).resolve() for p in paths))

    def forwards(self, architecture, partition, species, device):
        from model.decoder import FeedForwardNetwork, FeedForwardNetworkParams
        common_scaler = joblib.load(self.get_files(partition)[2])
        if architecture == "film":
            model = self.get_model(partition).to(device).eval()
            encoder = joblib.load(self.get_files(partition)[1])
            codes = dense_encoding(encoder, species)
            return [FixedSpeciesForward(model, code).to(device).eval() for code in codes]
        results = []
        shared_model = None
        for i, s in enumerate(species):
            folder = self.folder(architecture, partition, s if architecture == "specific" else None)
            if architecture == "specific" or shared_model is None:
                # Repository checkpoints may store the params dataclass, whereas the
                # stock decoder.load expects a dict. Load only this known safe class.
                with torch.serialization.safe_globals([FeedForwardNetworkParams]):
                    checkpoint = torch.load(folder / "antibiofilm_model.pth", map_location="cpu", weights_only=True)
                params = checkpoint["params"]
                if isinstance(params, dict):
                    params = FeedForwardNetworkParams.fromdict(params)
                if not isinstance(params, FeedForwardNetworkParams):
                    raise TypeError("Unsupported feed-forward checkpoint parameters.")
                shared_model = FeedForwardNetwork.from_params(params)
                shared_model.load_state_dict(checkpoint["model_state_dict"])
                shared_model.to(device).eval()
            target_scaler = joblib.load(folder / "normalizer.pkl")
            code = None
            if architecture == "concatenation":
                code = dense_encoding(joblib.load(folder / "encoder.pkl"), [s])[0]
            results.append(FixedSpeciesForward(shared_model, code, common_scaler, target_scaler).to(device).eval())
        return results


class FixedSpeciesForward(torch.nn.Module):
    """Keep the organism fixed and, if needed, map common coordinates differentiably."""

    def __init__(self, model, organism_code=None, common_scaler=None, target_scaler=None):
        super().__init__()
        self.model = model
        self.register_buffer("code", None if organism_code is None else torch.as_tensor(organism_code, dtype=torch.float32).reshape(1, -1))
        self.convert = common_scaler is not None
        if self.convert:
            for prefix, scaler in [("common", common_scaler), ("target", target_scaler)]:
                if scaler.n_features_in_ != 132:
                    raise ValueError("Expected a scaler for descriptors 768:900 only.")
                mean = scaler.mean_ if scaler.with_mean else np.zeros(132)
                scale = scaler.scale_ if scaler.with_std else np.ones(132)
                if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
                    raise ValueError("Invalid affine descriptor scaler.")
                self.register_buffer(f"{prefix}_mean", torch.as_tensor(mean, dtype=torch.float32))
                self.register_buffer(f"{prefix}_scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x):
        if self.convert:
            raw = x[:, 768:900] * self.common_scale + self.common_mean
            desc = (raw - self.target_mean) / self.target_scale
            x = torch.cat((x[:, :768], desc, x[:, 900:]), dim=1)
        y = self.model(x) if self.code is None else self.model(x, self.code.expand(len(x), -1))
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.shape != (len(x),) or not torch.isfinite(y).all():
            raise ValueError("Expected one finite pIC50 prediction per molecule.")
        return y


def validate_forward(forward, X, device):
    x = torch.tensor(X[:min(3, len(X))], device=device, requires_grad=True)
    y = forward(x)
    grad = torch.autograd.grad(y.sum(), x, allow_unused=True)[0]
    if grad is None or not torch.isfinite(grad).all():
        raise ValueError("Invalid molecular input gradient.")
    with torch.no_grad():
        repeat = forward(x)
        separate = torch.cat([forward(row[None]) for row in x])
    torch.testing.assert_close(y, repeat, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(y, separate, atol=1e-5, rtol=1e-4)


def integrate(forwards, X, baseline, config, n_steps=None):
    """Return IG, Captum delta and both endpoint predictions, using bounded GPU batches."""
    n, d = X.shape
    shape = (n, len(forwards))
    A = np.empty((*shape, d), np.float32)
    delta, prediction, reference = (np.empty(shape, np.float32) for _ in range(3))
    baseline = torch.as_tensor(baseline, device=config.device, dtype=torch.float32).reshape(1, d)
    for s, forward in enumerate(forwards):
        forward.eval()
        validate_forward(forward, X, config.device)
        ig = IntegratedGradients(forward, multiply_by_inputs=True)
        for start in range(0, n, config.molecule_batch):
            stop = min(n, start + config.molecule_batch)
            x = torch.tensor(X[start:stop], device=config.device, dtype=torch.float32)
            with torch.enable_grad():
                attribution, error = ig.attribute(x, baselines=baseline, n_steps=n_steps or config.n_steps,
                    method="gausslegendre", internal_batch_size=len(x) * config.integration_batch_multiplier,
                    return_convergence_delta=True)
            with torch.no_grad():
                yp, yb = forward(x), forward(baseline.expand(len(x), -1))
            A[start:stop, s] = attribution.detach().cpu().numpy()
            delta[start:stop, s] = error.detach().cpu().numpy()
            prediction[start:stop, s] = yp.cpu().numpy()
            reference[start:stop, s] = yb.cpu().numpy()
    result = dict(A=A, delta=delta, prediction=prediction, reference=reference)
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("Nonfinite attribution output.")
    return result


def compute_or_load(project, data, partition, config, cache_dir, architecture="film",
                    baseline=None, baseline_label="train_unique_mean", n_steps=None):
    baseline = data["baseline"] if baseline is None else np.asarray(baseline, np.float32)
    if baseline.shape != (len(data["names"]),) or not np.isfinite(baseline).all():
        raise ValueError("Invalid common molecular baseline.")
    paths = project.artifact_paths(architecture, partition, data["species"])
    sources = [project.root / p for p in
               ["model/full_model.py", "model/decoder.py", "model/interaction.py", "script/utils/data_load.py",
                "script/utils/activation_functions.py"]]
    metadata = dict(schema=1, architecture=architecture, partition=int(partition),
        baseline=baseline_label, baseline_hash=array_hash(baseline), n_steps=n_steps or config.n_steps,
        method="gausslegendre", dtype="float32", device=config.device, seed=config.seed,
        molecule_batch=config.molecule_batch, integration_batch_multiplier=config.integration_batch_multiplier,
        versions=versions(), species=data["species"].tolist(), features=data["names"].tolist(),
        input_hashes={key: array_hash(data[key]) for key in ["X_train", "X_test", "ids_train", "ids_test"]},
        artifacts={str(p.relative_to(project.root)): file_hash(p) for p in paths},
        sources={str(p.relative_to(project.root)): file_hash(p) for p in sources},
        helper_source_sha256=file_hash(__file__))
    encoded = json.dumps(metadata, sort_keys=True)
    key = hashlib.sha256(encoded.encode()).hexdigest()[:20]
    folder = Path(cache_dir) / architecture
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"partition_{partition}_{key}.npz"
    if path.exists() and not config.force_recompute:
        result = read_cache(path)
        if result["metadata"] != metadata:
            raise ValueError("Cache metadata mismatch.")
        print(f"Loaded {architecture}, partition {partition}: {path.name}")
    else:
        torch.manual_seed(config.seed)
        forwards = project.forwards(architecture, partition, data["species"], config.device)
        result = integrate(forwards, data["X_test"], baseline, config, n_steps)
        result.update(ids=data["ids_test"], species=data["species"], names=data["names"], baseline=baseline)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, metadata=encoded, **result)
        temporary.replace(path)
        result["metadata"] = metadata
        del forwards
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Computed {architecture}, partition {partition}: {path.name}")
    validate_cache(result)
    for key, expected in [("ids", data["ids_test"]), ("species", data["species"]),
                          ("names", data["names"]), ("baseline", baseline)]:
        if not np.array_equal(result[key], expected):
            raise ValueError(f"Misaligned cache {key}.")
    result["cache_path"] = str(path.resolve())
    return result


def validate_cache(result):
    n, s, d = len(result["ids"]), len(result["species"]), len(result["names"])
    if result["A"].shape != (n, s, d) or result["baseline"].shape != (d,):
        raise ValueError("Invalid attribution cache dimensions.")
    for key in ["delta", "prediction", "reference"]:
        if result[key].shape != (n, s):
            raise ValueError(f"Invalid {key} dimensions.")
    for key in ["A", "delta", "prediction", "reference", "baseline"]:
        if not np.isfinite(result[key]).all():
            raise ValueError(f"Nonfinite {key} in cache.")


def read_cache(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {k: archive[k] for k in archive.files if k != "metadata"}
        result["metadata"] = json.loads(str(archive["metadata"].item()))
    validate_cache(result)
    result["cache_path"] = str(Path(path).resolve())
    return result


def feature_metrics(A, names, config):
    A = np.asarray(A, np.float64)
    if A.ndim != 3 or A.shape[1] < 2 or A.shape[2] != len(names) or not np.isfinite(A).all():
        raise ValueError("Expected finite N x S x D attributions with S >= 2.")
    shared = A.mean(axis=1, keepdims=True)
    specific = A - shared
    H = np.mean(shared[:, 0] ** 2, axis=0)
    U = np.mean(specific ** 2, axis=(0, 1))
    T = np.mean(A ** 2, axis=(0, 1))
    np.testing.assert_allclose(T, H + U, rtol=1e-10, atol=1e-12)
    importance = np.abs(A).mean(axis=(0, 1))
    V = A.std(axis=1, ddof=0).mean(axis=0)
    df = pd.DataFrame(dict(feature=names, importance=importance, variability=V,
        relative_variability=safe_divide(V, importance), specificity=safe_divide(U, T),
        specific_rms=np.sqrt(U), shared_rms=np.sqrt(H), total_energy=T, shared_energy=H, specific_energy=U))
    labels = np.empty(len(names), dtype=object)
    for block, idx in block_indices(len(names)).items():
        labels[idx] = block
    df["block"] = labels
    for eps in config.epsilons:
        flips = (A.max(axis=1) > eps) & (A.min(axis=1) < -eps)
        # Preserve the preliminary notebook's definition: ANY relevant species.
        relevant = np.abs(A).max(axis=1) > eps
        df[f"sign_flip_{eps:g}"] = flips.mean(axis=0)
        df[f"coverage_{eps:g}"] = relevant.mean(axis=0)
        df[f"conditional_flip_{eps:g}"] = safe_divide(flips.sum(axis=0), relevant.sum(axis=0))
    df["sign_flip"] = df[f"sign_flip_{config.epsilon:g}"]
    df["relevance_coverage"] = df[f"coverage_{config.epsilon:g}"]
    df["conditional_sign_flip"] = df[f"conditional_flip_{config.epsilon:g}"]
    df["rank_importance"] = df.importance.rank(ascending=False, method="average")
    return df


def analyse(result, config):
    A = np.asarray(result["A"], np.float64)
    names, species = result["names"], result["species"]
    features = feature_metrics(A, names, config)
    importance, signed = np.abs(A).mean(axis=0), A.mean(axis=0)
    si, fi = np.indices(importance.shape)
    st = pd.DataFrame(dict(species=species[si.ravel()], feature=names[fi.ravel()],
        block=features.block.to_numpy()[fi.ravel()], importance=importance.ravel(),
        relative_importance=safe_divide(importance, importance.sum(axis=1, keepdims=True)).ravel(),
        signed=signed.ravel(), sign_consistency=safe_divide(signed, importance).ravel()))
    sb = st.groupby(["species", "block"], sort=False).agg(
        importance_sum=("importance", "sum"), importance_mean=("importance", "mean"),
        relative_importance=("relative_importance", "sum")).reset_index()
    blocks, correlations = [], []
    indices = {"Global": np.arange(len(names)), **block_indices(len(names))}
    for block, idx in indices.items():
        t = features.iloc[idx]
        total, specific, shared = t.total_energy.sum(), t.specific_energy.sum(), t.shared_energy.sum()
        blocks.append(dict(block=block, n_features=len(idx), importance_sum=t.importance.sum(),
            importance_mean=t.importance.mean(), relative_importance=float(safe_divide(t.importance.sum(), features.importance.sum())),
            variability_mean=t.variability.mean(), specificity=float(safe_divide(specific, total)),
            shared_fraction=float(safe_divide(shared, total)), specific_rms=np.sqrt(t.specific_energy.mean()),
            total_energy=total, shared_energy=shared, specific_energy=specific))
        for eps in config.epsilons:
            rho, p, n = spearman(t.specificity, t[f"sign_flip_{eps:g}"])
            correlations.append(dict(block=block, epsilon=eps, rho=rho, p_descriptive=p, n_features=n))
    pairwise = []
    for s, t in combinations(range(len(species)), 2):
        left, right = A[:, s], A[:, t]
        for eps in config.epsilons:
            flip = ((left > eps) & (right < -eps)) | ((left < -eps) & (right > eps))
            pairwise.append(pd.DataFrame(dict(species_a=species[s], species_b=species[t],
                feature=names, epsilon=eps, sign_flip=flip.mean(axis=0))))
    gap = result["prediction"] - result["reference"]
    residual = A.sum(axis=2) - gap
    diagnostics = []
    for s, name in enumerate(species):
        e = np.abs(result["delta"][:, s])
        tolerance = config.delta_atol + config.delta_rtol * np.abs(gap[:, s])
        diagnostics.append(dict(species=name, n_molecules=len(A), delta_abs_mean=e.mean(),
            delta_abs_median=np.median(e), delta_abs_p95=np.quantile(e, .95), delta_abs_max=e.max(),
            within_tolerance=(e <= tolerance).mean(),
            residual_abs_p95=np.quantile(np.abs(residual[:, s]), .95),
            delta_residual_discrepancy=np.max(np.abs(result["delta"][:, s] - residual[:, s]))))
    return dict(features=features, species_features=st, species_blocks=sb, blocks=pd.DataFrame(blocks),
        spearman=pd.DataFrame(correlations), pairwise=pd.concat(pairwise, ignore_index=True),
        convergence=pd.DataFrame(diagnostics))


def export_tables(tables, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)


def aggregate(partition_tables, config):
    if set(partition_tables) != set(config.partitions):
        raise ValueError("Aggregation requires all configured partitions; no silent partial summaries.")
    raw, summary = {}, {}
    for name, keys in TABLE_KEYS.items():
        long = pd.concat([t[name].assign(partition=p) for p, t in partition_tables.items()], ignore_index=True)
        metrics = [c for c in long.select_dtypes(include=np.number) if c not in keys + ["partition", "p_descriptive"]]
        grouped = long.groupby(keys, sort=False, dropna=False)[metrics].agg(["mean", "std", "median", "count"])
        grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
        raw[name], summary[name] = long, grouped.reset_index()
    return raw, summary


def write_rankings(summary, directory):
    table = summary["features"]
    rankings = []
    for block in ("Global",) + BLOCKS:
        sub = table if block == "Global" else table.loc[table.block.eq(block)]
        for metric in ("importance", "variability", "specificity", "specific_rms", "sign_flip"):
            sorted_table = sub.sort_values(f"{metric}_mean", ascending=False).copy()
            sorted_table.insert(0, "ranking", metric)
            sorted_table.insert(1, "ranking_scope", block)
            sorted_table.insert(2, "rank", np.arange(1, len(sorted_table) + 1))
            rankings.append(sorted_table)
    output = pd.concat(rankings, ignore_index=True)
    output.to_csv(Path(directory) / "feature_rankings.csv", index=False)
    return output


def short_species(name):
    words = name.split()
    return f"{words[0][0]}. {words[1]}" if len(words) >= 2 else name


def save_figure(fig, stem, directory, source, caption, registry):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("pdf", "svg", "png"):
        path = directory / f"{stem}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(str(path.name))
    source.to_csv(directory / f"{stem}_source.csv", index=False)
    registry.append(dict(figure=stem, files=paths, source=f"{stem}_source.csv", caption=caption))
    plt.close(fig)


def publication_figures(raw, summary, config, directory, species_order):
    """Create only the agreed manuscript and supplementary figure families."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    registry = []
    style = {"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
             "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
    with plt.rc_context(style):
        sns.set_style("ticks")
        # Main: energy fractions, averaged after computing the ratio in each partition.
        blocks = summary["blocks"].set_index("block").loc[["Global", *BLOCKS]].reset_index()
        x = np.arange(len(blocks))
        fig, ax = plt.subplots(figsize=(6.3, 3.4), constrained_layout=True)
        ax.bar(x, blocks.shared_fraction_mean, color="#9ebcda", label="Shared")
        ax.bar(x, blocks.specificity_mean, bottom=blocks.shared_fraction_mean,
               color="#8856a7", label="Species-specific")
        ax.errorbar(x, blocks.shared_fraction_mean, yerr=blocks.specificity_std,
                    fmt="none", color="black", capsize=3, linewidth=.8)
        ax.set(xticks=x, xticklabels=blocks.block, ylim=(0, 1.08), ylabel="Fraction of attribution energy")
        ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.2), ncol=2)
        save_figure(fig, "main_01_shared_specific", directory, blocks,
            "Shared and species-specific attribution energy fractions. Bars are equal-weight partition means; whiskers at the boundary show one sample SD of Q across partitions, not a confidence interval.", registry)

        # Main: descriptor-level relationship with across-partition mean coordinates.
        f = summary["features"].query("block == 'Descriptors'")
        fig, ax = plt.subplots(figsize=(4.8, 3.9), constrained_layout=True)
        size = 15 + 100 * safe_divide(f.importance_mean, max(f.importance_mean.max(), 1e-30))
        ax.scatter(f.specificity_mean, f.sign_flip_mean, s=size, color="#54278f", alpha=.65, edgecolors="none")
        selected = f.loc[f.feature.eq(config.pairwise_feature)]
        for row in selected.itertuples():
            ax.annotate(row.feature, (row.specificity_mean, row.sign_flip_mean), xytext=(4, 5), textcoords="offset points", fontsize=8)
        ax.set(xlabel="Species specificity (Q)", ylabel="Sign-reversal frequency", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        save_figure(fig, "main_02_specificity_sign_reversal", directory, f,
            f"Each point is a molecular descriptor, positioned at its equal-weight means across partitions. Area increases with mean absolute IG. Sign reversals use epsilon={config.epsilon:g}. Spearman coefficients are calculated separately within each partition (tables/spearman.csv), not from these mean coordinates.", registry)

        # Supplement: all four heatmaps, same selected descriptors and species order.
        top = f.nlargest(config.top_k, "importance_mean").feature.tolist()
        heat = summary["species_features"].loc[lambda t: t.feature.isin(top)]
        labels = [short_species(s) for s in species_order]
        metrics = [("importance", "Absolute importance", "viridis"),
                   ("relative_importance", "Relative importance", "viridis"),
                   ("signed", "Signed mean IG", "vlag"),
                   ("sign_consistency", "Sign consistency: mean(A) / mean(|A|)", "vlag")]
        fig, axes = plt.subplots(2, 2, figsize=(max(12, .48 * len(top)), 9), constrained_layout=True)
        for ax, (metric, title, cmap) in zip(axes.ravel(), metrics):
            matrix = heat.pivot(index="species", columns="feature", values=f"{metric}_mean").reindex(index=species_order, columns=top)
            kwargs = {}
            if metric == "sign_consistency":
                kwargs.update(vmin=-1, vmax=1, center=0)
            elif metric == "signed":
                bound = max(float(np.nanmax(np.abs(matrix))), 1e-12)
                kwargs.update(vmin=-bound, vmax=bound, center=0)
            else:
                kwargs.update(vmin=0)
            sns.heatmap(matrix, ax=ax, cmap=cmap, yticklabels=labels, **kwargs)
            ax.set(title=title, xlabel="", ylabel="")
            ax.tick_params(axis="x", labelrotation=60)
            ax.tick_params(axis="y", labelrotation=0)
        save_figure(fig, "supp_01_species_heatmaps", directory, heat,
            f"The same top {len(top)} descriptors are selected by mean global absolute importance across partitions. Entries are partition means. Relative importance is normalized using all molecular features within each species and partition. Sign consistency retains the preliminary definition mean(A)/mean(abs(A)); ratios are calculated before aggregation.", registry)

        # Supplement: fixed descriptor, no post-hoc per-partition reselection.
        pairs = summary["pairwise"].loc[lambda t: t.feature.eq(config.pairwise_feature) & t.epsilon.eq(config.epsilon)]
        if pairs.empty:
            raise ValueError(f"Pairwise descriptor not found: {config.pairwise_feature}")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
        for ax, statistic, title in zip(axes, ["mean", "std"], ["Mean reversal frequency", "SD across partitions"]):
            values = np.zeros((len(species_order), len(species_order)))
            lookup = {s: i for i, s in enumerate(species_order)}
            for row in pairs.to_dict("records"):
                i, j = lookup[row["species_a"]], lookup[row["species_b"]]
                values[i, j] = values[j, i] = row[f"sign_flip_{statistic}"]
            sns.heatmap(values, ax=ax, annot=True, fmt=".1%", vmin=0, vmax=1 if statistic == "mean" else None,
                        cmap="viridis", xticklabels=labels, yticklabels=labels)
            ax.set_title(title)
            ax.tick_params(axis="x", labelrotation=55)
            ax.tick_params(axis="y", labelrotation=0)
        save_figure(fig, "supp_02_species_pair_sign_reversals", directory, pairs,
            f"Pairwise sign reversals for the preselected descriptor {config.pairwise_feature}, epsilon={config.epsilon:g}. Denominator: all unique test molecules in each partition. Left: equal-weight partition mean; right: sample SD. The diagonal is zero by definition.", registry)

        # Supplement: four coefficients for every partition and descriptive mean +/- SD.
        correlations = raw["spearman"].query("block == 'Descriptors'")
        agg_corr = summary["spearman"].query("block == 'Descriptors'").set_index("epsilon").reindex(config.epsilons)
        fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
        positions = np.arange(len(config.epsilons))
        for _, group in correlations.groupby("partition"):
            group = group.set_index("epsilon").reindex(config.epsilons)
            ax.plot(positions, group.rho, color="#9e9ac8", alpha=.6, linewidth=.8)
        ax.errorbar(positions, agg_corr.rho_mean, yerr=agg_corr.rho_std, fmt="o-", color="#54278f", capsize=4,
                    label="Mean ± SD across partitions")
        ax.set(xticks=positions, xticklabels=[f"{e:g}" for e in config.epsilons], xlabel="Sign threshold (epsilon)",
               ylabel="Spearman rho(Q, reversal frequency)", ylim=(-1.05, 1.05))
        ax.legend(frameon=False, fontsize=8)
        save_figure(fig, "supp_03_epsilon_sensitivity", directory, correlations,
            "Descriptor-level Spearman correlations calculated separately in each partition at four sign thresholds. Thin lines are partitions; points and bars are the equal-weight mean and sample SD. P-values are descriptive and are not combined.", registry)

        # Supplement: importance by representation, reporting total and per-feature means.
        source = blocks.loc[blocks.block.ne("Global")].copy()
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), constrained_layout=True)
        for ax, metric, ylabel in zip(axes, ["relative_importance", "importance_mean"],
                                      ["Fraction of absolute importance", "Mean absolute IG per feature"]):
            ax.bar(source.block, source[f"{metric}_mean"], yerr=source[f"{metric}_std"], capsize=3, color="#756bb1")
            ax.set_ylabel(ylabel)
        save_figure(fig, "supp_04_representation_importance", directory, source,
            "Representation-level absolute importance: its fraction of the total (left), and mean per feature (right). Bars/whiskers are partition means/sample SD. The latter accounts for unequal block sizes. Fragment variables are RDKit fr_* descriptors, not binary fingerprints.", registry)
    (directory / "figure_manifest.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return pd.DataFrame(registry)


def paper_report(partition_tables, config, output_dir, species):
    raw, summary = aggregate(partition_tables, config)
    output_dir = Path(output_dir)
    export_tables(raw, output_dir / "tables" / "by_partition")
    export_tables(summary, output_dir / "tables" / "summary")
    rankings = write_rankings(summary, output_dir / "tables" / "summary")
    figures = publication_figures(raw, summary, config, output_dir / "figures", list(species))
    (output_dir / "analysis_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return dict(raw=raw, summary=summary, rankings=rankings, figures=figures)


def audit_compound_vectors(project, partitions, output_dir):
    """Export pre-existing input inconsistencies before any costly IG computation."""
    records, summaries = [], []
    for partition in partitions:
        frame = pd.read_csv(project.csv_path(partition))
        names = list(frame.columns[6:])
        bad = 0
        for identifier, rows in frame.groupby("curated_smiles", sort=False, dropna=False):
            if pd.isna(identifier):
                raise ValueError("Missing curated_smiles in input data.")
            if len(rows) < 2:
                continue
            values = rows.loc[:, names].to_numpy(dtype=float)
            if not np.allclose(values, values[0], rtol=1e-6, atol=1e-7):
                bad += 1
                spread = np.ptp(values, axis=0)
                records.append(dict(partition=partition, curated_smiles=identifier,
                    n_rows=len(rows), split_values="|".join(sorted(set(rows.train.astype(str)))),
                    molformer_max_spread=spread[:768].max(),
                    descriptor_max_spread=spread[768:900].max(),
                    fragment_max_spread=spread[900:].max()))
        summaries.append(dict(partition=partition, rows=len(frame),
                              unique_compounds=frame.curated_smiles.nunique(),
                              inconsistent_compounds=bad))
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(directory / "input_consistency_summary.csv", index=False)
    pd.DataFrame(records, columns=["partition", "curated_smiles", "n_rows", "split_values",
                 "molformer_max_spread", "descriptor_max_spread", "fragment_max_spread"]).to_csv(
                     directory / "input_consistency_conflicts.csv", index=False)
    if records:
        raise ValueError(
            "Repeated curated_smiles have inconsistent molecular vectors. "
            "See input_consistency_summary.csv and input_consistency_conflicts.csv. "
            "Resolve the upstream MolFormer extraction issue before using a unique-molecule panel; "
            "no arbitrary vector selection or averaging has been applied."
        )
    return pd.DataFrame(summaries)


def run_film(project, config, cache_dir, output_dir):
    species, names, raw_names = project.schema(config.partitions[0])
    if config.pairwise_feature not in names[768:900]:
        raise ValueError("The selected pairwise descriptor must occur in the descriptor block.")
    for p in config.partitions:  # Fail before a costly run if trained artifacts are missing.
        project.artifact_paths("film", p, species)
        if not project.csv_path(p).is_file():
            raise FileNotFoundError(project.csv_path(p))
    audit_compound_vectors(project, config.partitions, output_dir)
    tables, paths, coverage = {}, {}, []
    for partition in config.partitions:
        data = project.prepare(partition, species, names, raw_names)
        result = compute_or_load(project, data, partition, config, cache_dir)
        tables[partition] = analyse(result, config)
        paths[partition] = result["cache_path"]
        folder = Path(output_dir) / "partitions" / f"partition_{partition}"
        export_tables(tables[partition], folder)
        coverage.append(data["coverage"].assign(partition=partition))
        (folder / "provenance.json").write_text(json.dumps(result["metadata"], indent=2), encoding="utf-8")
        if (tables[partition]["convergence"].within_tolerance < .95).any():
            warnings.warn(f"Partition {partition}: >5% of cases exceed completeness tolerance in at least one species.")
        del data, result
    pd.concat(coverage, ignore_index=True).to_csv(Path(output_dir) / "observed_coverage.csv", index=False)
    # Relative paths make the manifest portable when cache/output directories move together.
    import os
    portable = {str(p): os.path.relpath(path, Path(output_dir).resolve()) for p, path in paths.items()}
    manifest = Path(output_dir) / "cache_manifest.json"
    manifest.write_text(json.dumps(portable, indent=2), encoding="utf-8")
    pd.DataFrame({"feature": names, "original_csv_column": raw_names,
                  "molecular_index": np.arange(len(names))}).to_csv(Path(output_dir) / "feature_schema.csv", index=False)
    report = paper_report(tables, config, output_dir, species)
    return report


def reanalyse_manifest(manifest_path, config, output_dir):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if set(map(int, manifest)) != set(config.partitions):
        raise ValueError("The cache manifest must contain every configured partition.")
    tables, species, names = {}, None, None
    for partition in config.partitions:
        result = read_cache(manifest_path.parent / manifest[str(partition)])
        if result["metadata"]["n_steps"] != config.n_steps or result["metadata"]["architecture"] != "film" or result["metadata"]["baseline"] != "train_unique_mean":
            raise ValueError("Manifest does not describe the principal FiLM experiment.")
        if species is None:
            species, names = result["species"], result["names"]
        elif not np.array_equal(species, result["species"]) or not np.array_equal(names, result["names"]):
            raise ValueError("Incompatible cached schemas.")
        tables[partition] = analyse(result, config)
        del result
    return paper_report(tables, config, output_dir, species)


def compare_attributions(reference, other, config, same_baseline=True):
    for key in ["ids", "species", "names"] + (["baseline"] if same_baseline else []):
        if not np.array_equal(reference[key], other[key]):
            raise ValueError(f"Comparison misalignment: {key}")
    a, b = feature_metrics(reference["A"], reference["names"], config), feature_metrics(other["A"], other["names"], config)
    rows = []
    for block, idx in {"Global": np.arange(len(a)), **block_indices(len(a))}.items():
        for metric in ["importance", "specificity", "specific_rms"] + [f"sign_flip_{e:g}" for e in config.epsilons]:
            x, y = a.iloc[idx][metric], b.iloc[idx][metric]
            rho, _, n = spearman(x, y)
            finite = np.isfinite(x) & np.isfinite(y)
            difference = float((y[finite] - x[finite]).mean()) if finite.any() else np.nan
            rows.append(dict(block=block, metric=metric, rho=rho, n_features=n,
                             alternative_minus_reference=difference))
    return pd.DataFrame(rows)


def optional_study(project, config, cache_dir, output_dir, kind, include_zero=False):
    """Run the agreed architecture or baseline sensitivity comparison; never train models."""
    if kind not in {"architecture", "baseline"}:
        raise ValueError("kind must be architecture or baseline.")
    species, names, raw_names = project.schema(config.partitions[0])
    audit_compound_vectors(project, config.partitions, output_dir)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if kind == "architecture":
        for partition in config.partitions:
            for architecture in ["concatenation", "specific"]:
                project.artifact_paths(architecture, partition, species)
    blocks, comparisons, correlations, diagnostics = [], [], [], []
    for partition in config.partitions:
        data = project.prepare(partition, species, names, raw_names)
        ref = compute_or_load(project, data, partition, config, cache_dir)
        ref_tables = analyse(ref, config)
        label = "FiLM" if kind == "architecture" else "Train mean"
        blocks.append(ref_tables["blocks"].assign(condition=label, partition=partition))
        correlations.append(ref_tables["spearman"].assign(condition=label, partition=partition))
        diagnostics.append(ref_tables["convergence"].assign(condition=label, partition=partition))
        if kind == "architecture":
            alternatives = [("Concatenation", "concatenation", data["baseline"], "train_unique_mean"),
                            ("Species-specific MLPs", "specific", data["baseline"], "train_unique_mean")]
        else:
            rng = np.random.default_rng(config.seed + int(partition))
            index = int(rng.integers(len(data["X_train"])))
            alternatives = [("Train median", "film", np.median(data["X_train"], axis=0), "train_unique_median"),
                            ("Train molecule", "film", data["X_train"][index], f"train_molecule_{index}")]
            if include_zero:
                alternatives.append(("Zero", "film", np.zeros(len(names), np.float32), "zero_common_coordinates"))
        for condition, architecture, baseline, baseline_label in alternatives:
            alt = compute_or_load(project, data, partition, config, cache_dir, architecture, baseline, baseline_label)
            tables = analyse(alt, config)
            folder = directory / "partitions" / f"partition_{partition}" / condition.lower().replace(" ", "_")
            export_tables(tables, folder)
            (folder / "provenance.json").write_text(json.dumps(alt["metadata"], indent=2), encoding="utf-8")
            blocks.append(tables["blocks"].assign(condition=condition, partition=partition))
            correlations.append(tables["spearman"].assign(condition=condition, partition=partition))
            diagnostics.append(tables["convergence"].assign(condition=condition, partition=partition))
            comparisons.append(compare_attributions(ref, alt, config, same_baseline=kind == "architecture").assign(condition=condition, partition=partition))
            del alt
        del ref, data
    all_tables = dict(blocks=pd.concat(blocks, ignore_index=True), comparisons=pd.concat(comparisons, ignore_index=True),
                      spearman=pd.concat(correlations, ignore_index=True), convergence=pd.concat(diagnostics, ignore_index=True))
    export_tables(all_tables, directory / "tables" / "by_partition")
    summaries = {}
    for name, keys in [("blocks", ["condition", "block"]), ("comparisons", ["condition", "block", "metric"]),
                       ("spearman", ["condition", "block", "epsilon"]), ("convergence", ["condition", "species"])]:
        table = all_tables[name]
        metrics = [c for c in table.select_dtypes(include=np.number) if c not in keys + ["partition", "p_descriptive"]]
        t = table.groupby(keys, sort=False)[metrics].agg(["mean", "std", "count"])
        t.columns = [f"{m}_{s}" for m, s in t.columns]
        summaries[name] = t.reset_index()
    export_tables(summaries, directory / "tables" / "summary")
    # Plot paired partition trajectories and descriptive condition mean +/- SD.
    source = all_tables["blocks"].query("block == 'Global'")
    conditions = list(dict.fromkeys(source.condition))
    fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    for _, group in source.groupby("partition"):
        ax.plot(range(len(conditions)), group.set_index("condition").reindex(conditions).specificity,
                color="#bcbddc", alpha=.65, linewidth=.8)
    stats = summaries["blocks"].query("block == 'Global'").set_index("condition").reindex(conditions)
    ax.errorbar(range(len(conditions)), stats.specificity_mean, yerr=stats.specificity_std,
                fmt="o", color="#54278f", capsize=4)
    ax.set(xticks=range(len(conditions)), xticklabels=conditions, ylabel="Global species specificity (Q)", ylim=(0, 1))
    registry = []
    save_figure(fig, f"supp_optional_{kind}", directory / "figures", source,
        f"Optional {kind} sensitivity. Thin lines connect matched partitions; points/whiskers show means/sample SD. All conditions use identical test molecules and species. Baselines are common to species; architecture comparisons also share the same molecular baseline and input coordinate system.", registry)
    (directory / "figures" / "figure_manifest.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return dict(raw=all_tables, summary=summaries, figures=pd.DataFrame(registry))


def convergence_check(project, config, cache_dir, output_dir, sample_size=16):
    """Numerical control: compare 200 vs 400 steps on a fixed test subset per partition."""
    species, names, raw_names = project.schema(config.partitions[0])
    audit_compound_vectors(project, config.partitions, output_dir)
    rows = []
    for partition in config.partitions:
        data = project.prepare(partition, species, names, raw_names)
        low = compute_or_load(project, data, partition, config, cache_dir)
        rng = np.random.default_rng(config.seed + int(partition))
        idx = np.sort(rng.choice(len(data["X_test"]), min(sample_size, len(data["X_test"])), replace=False))
        subset = dict(data, X_test=data["X_test"][idx], ids_test=data["ids_test"][idx])
        high = compute_or_load(project, subset, partition, config, cache_dir,
                               baseline_label="train_unique_mean_convergence_subset", n_steps=2 * config.n_steps)
        a, b = low["A"][idx], high["A"]
        difference = np.abs(b - a)
        for epsilon in config.epsilons:
            sa = (a > epsilon).astype(int) - (a < -epsilon).astype(int)
            sb = (b > epsilon).astype(int) - (b < -epsilon).astype(int)
            rows.append(dict(partition=partition, epsilon=epsilon, n_molecules=len(idx),
                attribution_difference_mean=difference.mean(), attribution_difference_p95=np.quantile(difference, .95),
                attribution_difference_max=difference.max(), sign_disagreement=(sa != sb).mean(),
                delta_200_p95=np.quantile(np.abs(low["delta"][idx]), .95), delta_400_p95=np.quantile(np.abs(high["delta"]), .95)))
    table = pd.DataFrame(rows)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(output_dir) / "integration_convergence.csv", index=False)
    return table
