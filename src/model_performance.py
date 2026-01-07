import os
from time import time_ns

import numpy as np
import pandas as pd
from tqdm import tqdm

from flora_ctrl import NetworkConfig
from lora_model import LoraModel
from util import get_configuration_params

RNG = np.random.default_rng(42)


def _get_random_network_config(num_end_devices: int, num_gateways: int) -> NetworkConfig:
    # constant configuration
    transmission_powers = [16, 14, 12, 10, 8, 6, 4, 2]
    spreading_factors = [12, 11, 10, 9, 8, 7]

    min_pos = 10
    max_pos = 990

    placement_radius = 140

    # fixed gateway positions
    # gateway positions
    if num_gateways == 1:
        pos_gateways = np.array([[500, 500]])
    else:
        angles = np.linspace(0, 2 * np.pi, num_gateways, endpoint=False)
        x = placement_radius * np.cos(angles) + 500
        y = placement_radius * np.sin(angles) + 500
        pos_gateways = np.column_stack((x, y))

    # random end device positions
    theta = RNG.uniform(0, 2 * np.pi, num_end_devices)
    r = RNG.normal(placement_radius, placement_radius / 2.5, num_end_devices)
    pos_end_devices = np.repeat(np.array([[500, 500]]), num_end_devices, axis=0) + np.column_stack(
        (r * np.cos(theta), r * np.sin(theta))
    )

    # limit positions to the map boundaries
    pos_end_devices = np.clip(pos_end_devices, min_pos, max_pos)

    # choose transmission power and spreading factor for each end device
    tp = RNG.choice(transmission_powers, num_end_devices)
    sf = RNG.choice(spreading_factors, num_end_devices)

    return NetworkConfig(
        pos_end_device=pos_end_devices,
        pos_gateway=pos_gateways,
        initial_tp=tp,
        initial_sf=sf,
    )


if __name__ == "__main__":
    # define all network configurations to test
    number_of_end_devices = np.array([10, 50, 100, 500, 1000])
    number_of_gateways = np.array([1, 2, 3, 4])
    runs_per_configuration = 100

    configuration_params = get_configuration_params(
        (number_of_end_devices, number_of_gateways), runs_per_configuration
    )

    # prepare dataframe for storing results
    result_df = pd.DataFrame()

    # create dummy model to pre-load all imports
    model = LoraModel(*_get_random_network_config(1, 1).as_tuple)
    rss = model.rss_no_flat_fading
    rss_sample = model.rss
    pdr_gw = model.pdr_gateway
    pdr = model.pdr
    ee = model.ee

    # iterate over network configurations
    for i, (number_of_end_devices, number_of_gateways) in tqdm(
        enumerate(configuration_params), total=len(configuration_params)
    ):
        # prepare actual configuration
        network_config = _get_random_network_config(number_of_end_devices, number_of_gateways)

        # setup timer
        start_time = time_ns()

        # get metrics from model
        model = LoraModel(*network_config.as_tuple)
        rss = model.rss_no_flat_fading
        rss_sample = model.rss
        pdr_gw = model.pdr_gateway
        pdr = model.pdr
        ee = model.ee

        # measure execution time
        stop_time = time_ns()
        elapsed_time = stop_time - start_time

        # update result dataframe and store in file
        result_df = pd.concat(
            [
                result_df,
                pd.DataFrame(
                    [
                        {
                            "RUN_NO": (i % runs_per_configuration) + 1,
                            "NUM_END_DEVICES": number_of_end_devices,
                            "NUM_GATEWAYS": number_of_gateways,
                            "TIME": elapsed_time,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    # save results in file
    result_df.to_csv(os.path.join("result", "model_performance.csv"))
