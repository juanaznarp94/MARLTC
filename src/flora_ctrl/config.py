import os
from string import Template

import numpy as np

from util import get_repo_path

from .run import FLORA_ROOT

dirname = os.path.dirname(__file__)
TEMPLATE_PATH = os.path.join(dirname, "template.ini")


class NetworkConfig:
    def __init__(
        self,
        pos_end_device: np.ndarray,
        pos_gateway: np.ndarray,
        initial_tp: np.ndarray,
        initial_sf: np.ndarray,
    ):
        self.pos_end_device = pos_end_device
        self.pos_gateway = pos_gateway
        self.initial_tp = initial_tp
        self.initial_sf = initial_sf

    @property
    def as_tuple(self) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.pos_end_device.shape[0],
            self.pos_gateway.shape[0],
            self.pos_end_device,
            self.pos_gateway,
            self.initial_tp,
            self.initial_sf,
        )

    def to_inifile(
        self,
        filepath: os.PathLike,
        enable_adr: bool = False,
        simtime_days: int = 1,
        packet_generation_seconds: int = 1000,
    ):
        # load template inifile
        with open(TEMPLATE_PATH, "r", encoding="utf-8") as file:
            content = "".join(file.readlines())
        template = Template(content)

        # prepare network features for insertion into template file
        node_features = self._features_to_string(
            np.concatenate(
                (
                    np.arange(self.pos_end_device.shape[0]).reshape(-1, 1),
                    self.pos_end_device,
                    self.initial_tp.reshape(-1, 1),
                    self.initial_sf.reshape(-1, 1),
                ),
                axis=1,
            ),
            self._inifile_node_features,
        )
        gateway_features = self._features_to_string(
            np.concatenate(
                (
                    np.arange(self.pos_gateway.shape[0]).reshape(-1, 1),
                    self.pos_gateway,
                ),
                axis=1,
            ),
            self._inifile_gateway_features,
        )

        # replace sections in template
        output = template.safe_substitute(
            {
                "enable_adr": "true" if enable_adr else "false",
                "simtime_days": f"{simtime_days}d",
                "packet_generation_seconds": f"{packet_generation_seconds}s",
                "number_of_nodes": self.pos_end_device.shape[0],
                "number_of_gateways": self.pos_gateway.shape[0],
                "node_features": node_features,
                "gateway_features": gateway_features,
                "energy_consumption_parameter_file": get_repo_path(
                    os.path.join(FLORA_ROOT, "simulations", "energyConsumptionParameters.xml")
                ),
                "cloud_delay_file": get_repo_path(
                    os.path.join(FLORA_ROOT, "simulations", "cloudDelays.xml")
                ),
            }
        )

        # create actual inifile
        if os.path.dirname(filepath) != "":
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as file:
            file.write(output)

    @classmethod
    def _inifile_node_features(
        cls, idx: int, pos_x: float, pos_y: float, initial_tp: int, initial_sf: int
    ) -> str:
        idx = int(idx)
        return "\n".join(
            [
                f"**.loRaNodes[{idx}].**.initialX = {pos_x:.2f}m",
                f"**.loRaNodes[{idx}].**.initialY = {pos_y:.2f}m",
                f"**.loRaNodes[{idx}].**initialLoRaSF = {int(initial_sf)}",
                f"**.loRaNodes[{idx}].**initialLoRaTP = {int(initial_tp)}dBm",
                f"**.loRaNodes[{idx}].**initialLoRaBW = 125 kHz",
                f"**.loRaNodes[{idx}].**initialLoRaCR = 1",
                f"**.loRaNodes[{idx}].**dataSize = 10B",
            ]
        )

    @classmethod
    def _inifile_gateway_features(cls, idx: int, pos_x: float, pos_y: float) -> str:
        idx = int(idx)
        return "\n".join(
            [
                f"**.loRaGW[{idx}].**.initialX = {pos_x:.2f}m",
                f"**.loRaGW[{idx}].**.initialY = {pos_y:.2f}m",
            ]
        )

    @classmethod
    def _features_to_string(cls, features: np.ndarray, func: callable) -> str:
        return "\n".join(list(map(lambda x: func(*x), features.tolist())))
