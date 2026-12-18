from .baselines import KNNGraphSAGE, NodeMLP, PointNet
from .transolver import Transolver

REGISTRY = {
    "mlp": NodeMLP,
    "pointnet": PointNet,
    "graphsage": KNNGraphSAGE,
    "transolver": Transolver,
}


def build_model(name: str, **kwargs):
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
