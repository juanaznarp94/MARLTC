import logging
import os
import shutil
import tempfile
from datetime import datetime
from typing import Union

import numpy as np
import pandas as pd
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

from flora_ctrl import NetworkConfig, get_metrics, run_flora_sim
from lora_model import LoraModel
from util import get_configuration_params


def _get_random_network_config(
    num_end_devices: int, num_gateways: int, seed: int = 42
) -> NetworkConfig:
    # constant configuration
    transmission_powers = [16, 14, 12, 10, 8, 6, 4, 2]
    spreading_factors = [12, 11, 10, 9, 8, 7]

    min_pos = 0
    max_pos = 1000

    placement_radius = 250

    # initialize random number generator
    rng = np.random.default_rng(seed)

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
    x = rng.uniform(min_pos, max_pos, num_end_devices)
    y = rng.uniform(min_pos, max_pos, num_end_devices)
    pos_end_devices = np.column_stack((x, y))

    # choose transmission power and spreading factor for each end device
    tp = rng.choice(transmission_powers, num_end_devices)
    sf = rng.choice(spreading_factors, num_end_devices)

    return NetworkConfig(
        pos_end_device=pos_end_devices,
        pos_gateway=pos_gateways,
        initial_tp=tp,
        initial_sf=sf,
    )


def single_run(args: tuple):
    # decode arguments
    run_no, runs_per_configuration, configuration_params = args
    num_end_devices, num_gateways = configuration_params

    # initialize network configuration
    network_config = _get_random_network_config(num_end_devices, num_gateways, seed=run_no)

    # setup temporary directory for FLoRa run
    with tempfile.TemporaryDirectory() as tmpdir:
        # write network configuration to inifile
        inifile_path = os.path.join(tmpdir, "config.ini")
        network_config.to_inifile(inifile_path, simtime_days=5)

        # run FLoRa simulation
        logfile, scalarfile, _ = run_flora_sim(inifile_path, tmpdir, "result")

        # get metrics
        try:
            flora_pdr, flora_ee = get_metrics(scalarfile)
        except FileNotFoundError:
            shutil.copy(logfile, os.path.join("result", f"error_{run_no}.log"))
            return

    # simulate same network on model
    model = LoraModel(*network_config.as_tuple)

    # prepare dataframe for storing results
    result_df = pd.DataFrame()

    # update result dataframe with gateway positions
    result_df = pd.concat(
        [
            result_df,
            pd.DataFrame(
                {
                    "RUN_NO": (run_no % runs_per_configuration),
                    "NUM_END_DEVICES": num_end_devices,
                    "NUM_GATEWAYS": num_gateways,
                    "GATEWAY": np.arange(num_gateways),
                    "POS_X": network_config.pos_gateway[:, 0],
                    "POS_Y": network_config.pos_gateway[:, 1],
                }
            ),
        ],
        ignore_index=True,
    )
    # update result dataframe with metrics
    result_df = pd.concat(
        [
            result_df,
            pd.DataFrame(
                {
                    "RUN_NO": (run_no % runs_per_configuration),
                    "NUM_END_DEVICES": num_end_devices,
                    "NUM_GATEWAYS": num_gateways,
                    "END_DEVICE": np.arange(num_end_devices),
                    "POS_X": network_config.pos_end_device[:, 0],
                    "POS_Y": network_config.pos_end_device[:, 1],
                    "SF": network_config.initial_sf,
                    "TP": network_config.initial_tp,
                    "flora_PDR": flora_pdr,
                    "flora_EE": flora_ee,
                    "model_PDR": model.pdr,
                    "model_EE": model.ee,
                }
            ),
        ],
        ignore_index=True,
    )
    # store dataframe in file
    result_df.to_csv(os.path.join("result", f"model_verification_full_{run_no}.csv"))


if __name__ == "__main__":
    # basic setup
    NUM_WORKERS = 8
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s > %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )

    # define all network configurations to test
    number_of_end_devices = np.array([10, 50, 100, 500])
    number_of_gateways = np.array([1, 2, 3, 4])
    runs_per_configuration = 5

    configuration_params = get_configuration_params(
        (number_of_end_devices, number_of_gateways), runs_per_configuration
    )

    # iterate over configurations with multiple processes
    logging.info(f"Starting full model verification with {NUM_WORKERS} worker processes")
    process_map(
        single_run,
        list(
            zip(
                list(range(len(configuration_params))),
                [runs_per_configuration] * len(configuration_params),
                configuration_params,
            )
        ),
        max_workers=NUM_WORKERS,
    )

    # combine single result files (from worker processes)
    logging.info("Combining result files")
    result_df = pd.DataFrame()
    for run_no in range(len(configuration_params)):
        try:
            result_df = pd.concat(
                [
                    result_df,
                    pd.read_csv(
                        os.path.join("result", f"model_verification_full_{run_no}.csv"), index_col=0
                    ),
                ],
                ignore_index=True,
            )
        except FileNotFoundError:
            logging.warning(
                f"Result file for run number {run_no} not found - check 'error_{run_no}.log'"
            )

    # store dataframe in file
    logging.info("Storing combined result file")
    result_df.to_csv(os.path.join("result", "model_verification_full.csv"))

    # delete single result files
    for run_no in range(len(configuration_params)):
        try:
            os.remove(os.path.join("result", f"model_verification_full_{run_no}.csv"))
        except FileNotFoundError:
            pass

    logging.info("All done")
