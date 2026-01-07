from ray.rllib.utils import check_env

from lora_model import LoraEnv


def test_environment_basic():
    check_env(
        LoraEnv(
            config={
                "num_end_devices": 10,
                "num_gateways": 1,
                "rss_history_size": 5,
                "max_simulation_steps": 500,
            }
        )
    )
