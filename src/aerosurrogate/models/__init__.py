from .baselines import KNNGraphSAGE, NodeMLP, PointNet
from .near_wall import N_EXTRA, NearWall
from .transolver import Transolver

REGISTRY = {
    "mlp": NodeMLP,
    "pointnet": PointNet,
    "graphsage": KNNGraphSAGE,
    "transolver": Transolver,
}


def build_model(name: str, near_wall: dict | None = None, **kwargs):
    """`near_wall`: options for the NearWall wrapper, or None for the plain model."""
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(REGISTRY)}")
    if near_wall is None:
        return REGISTRY[name](**kwargs)
    return NearWall(REGISTRY[name](in_dim=7 + N_EXTRA, **kwargs), **near_wall)
