import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tqdm import tqdm

from flora_ctrl import NetworkConfig, get_metrics, run_flora_sim
from lora_model import LoraModel
from util import get_configuration_params


def single_node():
    # define network configurations to test
    distance = 50
    sf = np.array([7, 9, 12])
    tp = 4
    num_runs_per_config = 1

    configuration_params = get_configuration_params((sf,), num_runs_per_config)

    # prepare dataframe for storing results
    result_df = pd.DataFrame()

    # iterate over network configurations
    for i, (sf,) in tqdm(enumerate(configuration_params), total=len(configuration_params)):
        # prepare actual configuration
        network_config = NetworkConfig(
            pos_end_device=np.array([[0, distance]]),
            pos_gateway=np.array([[0, 0]]),
            initial_tp=np.array([tp]),
            initial_sf=np.array([sf]),
        )

        # run FLoRa simulation and get metrics
        with TemporaryDirectory() as tempdir:
            inifile_path = os.path.join(tempdir, "config.ini")
            network_config.to_inifile(inifile_path, simtime_days=7)

            _, scalarfile, _ = run_flora_sim(inifile_path, tempdir, "result")

            flora_pdr, flora_ee = get_metrics(scalarfile)

        # get metrics from model
        model = LoraModel(*network_config.as_tuple)

        # update result dataframe and store in file
        result_df = pd.concat(
            [
                result_df,
                pd.DataFrame(
                    [
                        {
                            "DIST": distance,
                            "SF": sf,
                            "TP": tp,
                            "flora_pdr": flora_pdr[0],
                            "flora_ee": flora_ee[0],
                            "model_pdr": model.pdr[0],
                            "model_ee": model.ee[0],
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        result_df.to_csv(os.path.join("result", "model_verification_dev_single.csv"))


def multi_node():
    # define network configurations to test
    distance = 50
    sf = 12
    tp = 16
    num_nodes = np.array([10, 50, 100, 500, 1000])
    num_runs_per_config = 1

    configuration_params = get_configuration_params((num_nodes,), num_runs_per_config)

    # prepare dataframe for storing results
    result_df = pd.DataFrame()

    # iterate over network configurations
    for i, (num_nodes,) in tqdm(enumerate(configuration_params), total=len(configuration_params)):
        # prepare actual configuration
        network_config = NetworkConfig(
            pos_end_device=np.repeat(np.array([[0, distance]]), num_nodes, axis=0),
            pos_gateway=np.array([[0, 0]]),
            initial_tp=np.repeat(np.array([tp]), num_nodes, axis=0),
            initial_sf=np.repeat(np.array([sf]), num_nodes, axis=0),
        )

        # run FLoRa simulation and get metrics
        with TemporaryDirectory() as tempdir:
            inifile_path = os.path.join(tempdir, "config.ini")
            network_config.to_inifile(inifile_path)

            _, scalarfile, _ = run_flora_sim(inifile_path, tempdir, "result")

            flora_pdr, flora_ee = get_metrics(scalarfile)

        # get metrics from model
        model = LoraModel(*network_config.as_tuple)

        # update result dataframe and store in file
        result_df = pd.concat(
            [
                result_df,
                pd.DataFrame(
                    {
                        "NUM_NODES": num_nodes,
                        "NODE": np.arange(num_nodes),
                        "DIST": distance,
                        "SF": sf,
                        "TP": tp,
                        "flora_pdr": flora_pdr,
                        "flora_ee": flora_ee,
                        "model_pdr": model.pdr,
                        "model_ee": model.ee,
                    }
                ),
            ],
            ignore_index=True,
        )
        result_df.to_csv(os.path.join("result", "model_verification_dev_multi.csv"))


if __name__ == "__main__":
    # test configuration for single node - verify PDR and EE calculation
    print("Starting verification for single node")
    single_node()

    # test configuration for multiple nodes on same channel at same distance - verify reduction in PDR with increasing congestion
    print("Starting verification for multiple nodes")
    multi_node()
