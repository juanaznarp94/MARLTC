import numpy as np


def get_configuration_params(params: tuple[np.ndarray], runs_per_configuration: int) -> np.ndarray:
    grid = np.meshgrid(*params)
    return np.column_stack([np.repeat(p.flatten(), runs_per_configuration) for p in grid])
