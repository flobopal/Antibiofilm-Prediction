from argparse import Namespace
import yaml
import os
from pathlib import Path
import torch
import pandas as pd
from rdkit import Chem

def compute_embeddings(input_file: str, output_file: str, smiles_column: str, organism_column: str):
    from .tokenizer.tokenizer import MolTranBertTokenizer
    from .train_pubchem_light import LightningModule

    folder = Path(os.path.dirname(os.path.realpath(__file__)))

    with open(folder / Path("Pretrained MoLFormer", "hparams.yaml"), "r") as f:
        config = Namespace(**yaml.safe_load(f))

    tokenizer = MolTranBertTokenizer(folder / 'bert_vocab.txt')

    ckpt = folder / Path('Pretrained MoLFormer', 'checkpoints', 'N-Step-Checkpoint_3_30000.ckpt')
    lm = LightningModule(config, tokenizer.vocab).load_from_checkpoint(ckpt, config=config, vocab=tokenizer.vocab)

    df = pd.read_csv(input_file)
    smiles = df[smiles_column].apply(canonicalize)
    X = embed(lm, smiles, tokenizer, seed=getattr(config, "seed", 12345)).numpy()
    embeddings_df = pd.DataFrame(X, index=df.index)
    merged_df = pd.concat([df[[organism_column, smiles_column]], embeddings_df], axis=1)
    merged_df.to_csv(output_file, index=False)

def batch_split(data, batch_size=64):
    i = 0
    while i < len(data):
        yield data[i:min(i+batch_size, len(data))]
        i += batch_size

def prepare_deterministic_inference(model, seed=12345):
    """Initialize random attention projections once per extraction, then freeze them.

    eval() alone does not stop fast-transformers from redrawing feature maps.
    Resetting the local sampling seed makes separate extraction calls agree;
    fork_rng preserves the caller's random state. Numerical roundoff can still
    differ between hardware, library versions and batch sizes.
    """
    model.eval()
    device = model.tok_emb.weight.device
    devices = [device.index] if device.type == "cuda" else []
    maps = []
    for layer in model.blocks.modules():
        feature_map = getattr(layer, "feature_map", None)
        if feature_map is not None and hasattr(feature_map, "omega"):
            if not all(hasattr(feature_map, name) for name in
                       ("deterministic_eval", "_calls", "new_feature_map")):
                raise RuntimeError("This fast-transformers version does not support deterministic evaluation.")
            if all(feature_map is not existing for existing in maps):
                maps.append(feature_map)
    if not maps:
        raise RuntimeError("No supported random attention feature maps found in MolFormer.")
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        for feature_map in maps:
            feature_map.deterministic_eval = False
            feature_map._calls = -1  # Force initialization even if redraw > 1.
            feature_map.new_feature_map(device)
            feature_map.omega = feature_map.omega.to(dtype=model.tok_emb.weight.dtype)
            if not torch.isfinite(feature_map.omega).all() or not torch.any(feature_map.omega != 0):
                raise RuntimeError("Random attention projections were not initialized correctly.")
            feature_map.deterministic_eval = True


def embed(model, smiles, tokenizer, batch_size=64, seed=12345):
    from fast_transformers.masking import LengthMask as LM

    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    smiles = list(smiles)
    if not smiles:
        return torch.empty((0, model.tok_emb.embedding_dim))
    unique = list(dict.fromkeys(smiles))
    positions = {value: i for i, value in enumerate(unique)}
    inverse = torch.tensor([positions[value] for value in smiles], dtype=torch.long)
    prepare_deterministic_inference(model, seed)
    device = model.tok_emb.weight.device
    embeddings = []
    for batch in batch_split(unique, batch_size=batch_size):
        batch_enc = tokenizer.batch_encode_plus(batch, padding=True, add_special_tokens=True)
        idx, mask = torch.tensor(batch_enc['input_ids'], device=device), torch.tensor(batch_enc['attention_mask'], device=device)
        with torch.no_grad():
            token_embeddings = model.blocks(model.tok_emb(idx), length_mask=LM(mask.sum(-1)))
        # average pooling over tokens
        input_mask_expanded = mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        embedding = sum_embeddings / sum_mask
        embeddings.append(embedding.detach().cpu())
    return torch.cat(embeddings)[inverse]

def canonicalize(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True, isomericSmiles=False)
