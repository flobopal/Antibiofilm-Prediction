import torch
from torch import nn
from typing import Optional, Self
from script.utils.activation_functions import get_activation
from script.utils.data_load import data_load
from script.tasks.train import train_model as _train_model
from script.utils.organisms import get_organisms_column
from script.utils.weights import organism_loss_weights

class AdditiveModel(nn.Module):


    def __init__(self, input_dim: int, n_organisms: int, layer_dims: list[int], activations: str|list[str], dropout: float=0.1, last_activation_params: Optional[dict] = None):
        super().__init__()
        if isinstance(activations, str):
            activations = [activations]*(len(layer_dims)+1)
        assert len(layer_dims)+1 == len(activations), "length of activations should match length of layers"

        layers = [nn.Linear(input_dim, 1024), nn.LayerNorm(1024), nn.SiLU()]
        dim = 1024

        self.args = {
            "input_dim": input_dim,
            "n_organisms": n_organisms,
            "layer_dims": layer_dims,
            "activations": activations,
            "dropout": dropout,
            "last_activation_params": last_activation_params,
        }

        #Add hidden layers
        for next_dim, act_name in zip(layer_dims, activations):
            layers.append(get_activation(act_name))
            layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(dim, next_dim))
            dim = next_dim

        #Add output layer
        layers.append(get_activation(activations[-1], last_activation_params))
        layers.append(nn.Dropout(dropout))
        layers.append(last_layer:=nn.Linear(dim, 1))
        nn.init.constant_(last_layer.bias, 6.0)
        self.model = nn.Sequential(*layers)

        #Species Linear layer
        self.species_bias = nn.Linear(n_organisms, 1, bias=False)
        nn.init.zeros_(self.species_bias.weight)


    def forward(self, Xd, Xp):
        x = self.model(Xd)
        x += self.species_bias(Xp)
        return x.squeeze(-1)

    def save(self, path: str):
        data = self.args | {"state_dict": self.state_dict()}
        torch.save(data, path)

    @classmethod
    def load(cls, path: str):
        checkpoint = torch.load(path, map_location=torch.device("cpu"))
        state_dict = checkpoint.pop("state_dict")
        model = cls(**checkpoint)
        model.load_state_dict(state_dict)
        return model

def train_model(
        data_path: str,
        features_start: int | str = 0,
        features_end: Optional[int | str] = None,
        organism_encoder_path: Optional[str] = None,
        organism_column: Optional[str | int] = None,
        normalizer_path: Optional[str] = None,
        normalizer_start: Optional[int] = None,
        normalizer_end: Optional[int] = None,
        output_column: Optional[int | str] = None,
        train_test_column: Optional[str] = None,
        train_test_value: Optional[str] = None,
        hidden_dims: list[int] =[2**5, 2**9],
        activations: list[str] = ["relu", "relu", "relu"],
        dropout: float = 0.5,
        lr: float = 1e-5,
        num_epochs: int = 2**8,
        batch_size: int = 64,
        scheduler_name: Optional[str] = None,
        scheduler_kwargs: Optional[dict] = None,
        last_activation_params: Optional[dict] = None,
        save_path: Optional[str] = None,
        weighted_loss: bool = False,
        verbose: bool = True
) -> AdditiveModel:


    tensors = Xd, Xp, y = data_load(
        data_path,
        features_start=features_start,
        features_end=features_end,
        organism_encoder_path=organism_encoder_path,
        organism_column=organism_column,
        normalizer_path=normalizer_path,
        normalizer_start=normalizer_start,
        normalizer_end=normalizer_end,
        output_column=output_column,
        train_test_column=train_test_column,
        train_test_value=train_test_value
    )

    if weighted_loss:
        organisms = get_organisms_column(data_path, organism_column, None, train_test_column, train_test_value)
        weights = organism_loss_weights(organisms)
        tensors += (weights,)

    model = AdditiveModel(
        input_dim=Xd.shape[1],
        n_organisms=Xp.shape[1],
        layer_dims=hidden_dims,
        activations=activations,
        dropout=dropout,
        last_activation_params=last_activation_params
    )
    model.to(Xd.device)
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=True
    )
    model = _train_model(
        model=model,
        train_loader=train_loader,
        task_type='regression',
        optimizer=torch.optim.Adam(model.parameters(), lr=lr),
        num_epochs=num_epochs,
        scheduler_name=scheduler_name,
        scheduler_kwargs=scheduler_kwargs,
        weighted_loss=weighted_loss,
    )

    if save_path is not None:
        model.save(save_path)

    return model