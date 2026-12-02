from functools import cache

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from typing import Iterable, TypeAlias

default_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048
)

Fingerprint: TypeAlias = DataStructs.cDataStructs.ExplicitBitVect
Smiles: TypeAlias = str

def get_fingerprint(smiles: Smiles, generator = None) -> Fingerprint:
    if generator is None:
        generator = default_generator
    mol = Chem.MolFromSmiles(smiles)
    return generator.GetFingerprint(mol)

def tanimoto_similarities(
        compound: Smiles|Fingerprint,
        train_fps: Iterable[Fingerprint]):

    if isinstance(compound, Smiles):
        compound = get_fingerprint(compound)

    output = DataStructs.BulkTanimotoSimilarity(compound, train_fps)
    output.sort(reverse=True)
    return output

def applicability(compound: Smiles|Fingerprint, train_fps: Iterable[Fingerprint], k=3):
    sims = tanimoto_similarities(compound, train_fps)[:k]
    return sum(sims) / k

def applicability_threshold(fps, k=3, q=0.05):

    fps = list(fps)

    # Matriz de similitud de Tanimoto
    similarities = np.array([
        DataStructs.BulkTanimotoSimilarity(fp, fps)
        for fp in fps
    ])

    # Excluir la similitud consigo misma
    np.fill_diagonal(similarities, -np.inf)

    # Extraer los k vecinos más próximos
    top_k = np.partition(
        similarities, -k, axis=1
    )[:, -k:]

    # Aplicabilidad de cada molécula
    scores = top_k.mean(axis=1)

    # Umbral del dominio de aplicabilidad
    return np.quantile(scores, q)