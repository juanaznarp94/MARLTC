import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tqdm import tqdm

from flora_ctrl import NetworkConfig, get_metrics, run_flora_sim
from lora_model import LoraModel
from util import get_configuration_params

if __name__ == "__main__":
    # define network configurations to test
    distance = np.array([20, 50, 100])
    sf = np.array([7, 8, 9, 10, 11, 12])
    tp = np.array([2, 4, 6, 8, 10, 12, 14, 16])
    num_runs_per_config = 1

    configuration_params = get_configuration_params((distance, sf, tp), num_runs_per_config)

    # prepare dataframe for storing results
    result_df = pd.DataFrame()

    # iterate over network configurations
    for i, (distance, sf, tp) in tqdm(
        enumerate(configuration_params), total=len(configuration_params)
    ):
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
            network_config.to_inifile(inifile_path, simtime_days=5)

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
        result_df.to_csv(os.path.join("result", "model_verification_simple.csv"))
