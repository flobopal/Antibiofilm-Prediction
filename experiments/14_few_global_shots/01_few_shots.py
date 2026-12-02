import random

import pandas as pd
import numpy as np
import sys
import os
import shutil
from pathlib import Path
from sklearn.metrics import mean_squared_error
from sklearn.utils import shuffle
import json

import torch
sys.path.append(os.getcwd())
from model.full_model import train_model
from script.utils.data_load import data_load
import importlib

train_file = importlib.import_module("experiments.01_model.02_train_and_eval")


DATA_PARAMS = dict(
    features_start=6,
    features_end=None,
    organism_column="target_organism",
    output_column="pIC50",
    normalizer_start=768,
    normalizer_end=900,
)

MODEL_PARAMS = {
    **DATA_PARAMS,
    **train_file.BEST_PARAMS
}

CURRENT_PATH = Path(os.path.abspath(__file__)).parent
JSON_PATH = CURRENT_PATH / "results.json"

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

def train_and_eval(train, test):
    temp_path = CURRENT_PATH / "temp"
    temp_path.mkdir()
    try:
        model = train_model(
            train,
            normalizer_path=temp_path/"normalizer.pkl",
            organism_encoder_path=temp_path/"encoder.pkl",
            train_test_column="train",
            train_test_value="True",
            **MODEL_PARAMS
        )
        Xd, Xp, y_real = data_load(
            test,
            normalizer_path=temp_path/"normalizer.pkl",
            organism_encoder_path=temp_path/"encoder.pkl",
            train_test_column="train",
            train_test_value="False",
            **DATA_PARAMS
        )
        model.eval()
        with torch.no_grad():
            y_pred = model(Xd, Xp).detach().cpu().numpy()
        y_real = y_real.detach().cpu().numpy()
        return mean_squared_error(y_real, y_pred)**.5
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)



def evaluate_specific_k(
        species: str,
        n_partition: int,
        general_train_df:pd.DataFrame,
        specific_train_df,
        test_df:pd.DataFrame,
        k_species:int,
        datalog:list[dict]):

    if (species in ("Pseudoalteromonas ulvae", "Raoultella planticola")
            and k_species) > 16:
        return

    k_specific_df = specific_train_df.iloc[:k_species,:]
    k_specific_rmse = train_and_eval(k_specific_df, test_df)
    for k_proportion in [0, 0.1, 0.25, 0.5, 0.75, 1]:
        k_general = round(k_proportion*len(general_train_df))
        print(f"=== {k_species} specific | {k_general} general ===")
        if any(
            record["species"] == species and
            record["k_species"] == k_species and
            record["k_general"] == k_general and
            record["n_partition"] == n_partition
            for record in datalog
        ): continue
        if k_general:
            k_general_df = general_train_df.iloc[:k_general,:]
            k_general_df = pd.concat([k_general_df, k_specific_df])
        else:
            k_general_df = k_specific_df
        k_general_rmse = train_and_eval(k_general_df, test_df)
        datalog.append(dict(
            species = species,
            k_species = k_species,
            k_proportion = k_proportion,
            k_general = k_general,
            n_partition = n_partition,
            specific_rmse = k_specific_rmse,
            general_rmse = k_general_rmse,
            difference = k_general_rmse - k_specific_rmse
        ))
        with open(JSON_PATH, "w") as file:
            json.dump(datalog, file, indent=1)

def evaluate_specie(data, species, n_partition, datalog):

    specific_train_df = data[data.train & data.target_organism.eq(species)]
    specific_train_df = shuffle(specific_train_df)
    general_train_df = data[
        data.train
        & data.target_organism.ne(species)
        & ~data.curated_smiles.isin(specific_train_df.curated_smiles)]
    general_train_df = shuffle(general_train_df)
    test_df = data[~data.train & data.target_organism.eq(species)]

    for k in [4,8,16,32]:
        evaluate_specific_k(species, n_partition,
                            general_train_df, specific_train_df, test_df,
                            k, datalog)

def evaluate_partition(n_partition, datalog):
    data = pd.read_csv(f"dataset/split_by_compound/compound_split_{n_partition}.csv")
    print(f"============ PARTITION {n_partition}/10 ============")
    for species in data.target_organism.unique():
        print("===========", species.upper(), "===========")
        evaluate_specie(data, species, n_partition, datalog)

datalog = []
if os.path.exists(JSON_PATH):
    with open(JSON_PATH, "r") as file:
        datalog =  json.load(file)
for n_partition in range(10):
    evaluate_partition(n_partition, datalog)