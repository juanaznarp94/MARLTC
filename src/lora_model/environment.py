from typing import Any

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from .model import LoraModel


class LoraEnv(MultiAgentEnv):
    SCALE_LIMITS_RSS = (-140, -110)
    SCALE_LIMITS_SNR = (-20, 10)
    SCALE_LIMITS_SF = (np.min(LoraModel.ALLOWED_SFS), np.max(LoraModel.ALLOWED_SFS))
    SCALE_LIMITS_TP = (np.min(LoraModel.ALLOWED_TPS), np.max(LoraModel.ALLOWED_TPS))
    SCALE_LIMITS_PDR_THRESHOLD = (0.0, 0.95)

    def __init__(self, config: dict[str, Any]):
        super().__init__()

        # the basic environment configuration
        if isinstance(config["num_end_devices"], int):
            self._num_end_devices = config["num_end_devices"]
            self._limits_num_end_devices = None
        elif isinstance(config["num_end_devices"], tuple):
            self._limits_num_end_devices = config["num_end_devices"]
        self._num_gateways = config["num_gateways"]
        self._history_size = config["history_size"]
        self._measured_value = config["measured_value"]
        if isinstance(config["pdr_threshold"], str) and config["pdr_threshold"] == "random":
            self._random_pdr_threshold = True
        else:
            self._random_pdr_threshold = False
            self._pdr_threshold_shared = config["pdr_threshold"]
            if (
              (self._pdr_threshold_shared < self.SCALE_LIMITS_PDR_THRESHOLD[0]) or
              (self._pdr_threshold_shared > self.SCALE_LIMITS_PDR_THRESHOLD[1])
                ):
              raise ValueError(f"PDR_threshold must be within {self.SCALE_LIMITS_PDR_THRESHOLD}")

        self._max_simulation_time_seconds = config["max_simulation_time_seconds"]
        self._placement_limits = config["placement_limits"]
        self._gateway_placement_radius = config["gateway_placement_radius"]
        self._adr_ack_limit = config["adr_ack_limit"]
        self._adr_ack_delay = config["adr_ack_delay"]

        # initialize internal RNG
        self.rng = np.random.default_rng()

        # observations contain
        #   - the measured values at each gateway of the last 'history_size' packets received by at least one gateway
        #   - the SF and TP of each of these packets
        #   - the amount of end devices in the network using each SF
        #   - the desired PDR threshold
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=((self._num_gateways + 2) * self._history_size + len(LoraModel.ALLOWED_SFS) + 1,),
            dtype=np.float64,
        )

        # actions contain the SF and TP to set
        self.action_space = gym.spaces.Dict(
            {
                "sf": gym.spaces.Discrete(len(LoraModel.ALLOWED_SFS)),
                "tp": gym.spaces.Discrete(len(LoraModel.ALLOWED_TPS)),
            }
        )

    def reset(self, *, seed=None, options=None) -> tuple[dict[int, Any], dict[int, Any]]:
        # reset RNG if desired
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # set number of end devices if ony limits have been defined
        if self._limits_num_end_devices is not None:
            self._num_end_devices = self.rng.integers(
                low=self._limits_num_end_devices[0],
                high=self._limits_num_end_devices[1],
                endpoint=True,
            )

        # automatically set PDR thresholds if desired
        if self._random_pdr_threshold:
            skew_factor = 3
            self._pdr_threshold = (1 - np.power(self.rng.uniform(0, 1, self._num_end_devices), skew_factor))
            self._pdr_threshold = self._pdr_threshold * (self.SCALE_LIMITS_PDR_THRESHOLD[1] - self.SCALE_LIMITS_PDR_THRESHOLD[0]) + self.SCALE_LIMITS_PDR_THRESHOLD[0]
        else:
          self._pdr_threshold = np.full((self._num_end_devices,), self._pdr_threshold_shared)

        # agent ids
        self._agent_ids = {i for i in range(self._num_end_devices)}

        # initialize simulation model
        self._model = LoraModel(
            self._num_end_devices,
            self._num_gateways,
            self._get_random_end_device_positions(),
            self._get_gateway_positions(),
            np.full((self._num_end_devices,), LoraModel.ALLOWED_TPS.max()),
            np.full((self._num_end_devices,), LoraModel.ALLOWED_SFS.max()),
            seed=self.rng.integers(0, 100000),
        )

        # set simulation end
        self._max_simulation_steps = np.ceil(
            self._max_simulation_time_seconds / self._model.PACKET_INTERVAL
        )
        self._num_simulation_steps = 0

        # reset value, SF and TP history storage
        self._packet_history = np.full(
            (self._num_end_devices, self._num_gateways + 2, self._history_size), np.nan
        )

        # reset memories for self-recovery of end devices
        self._adr_ack_cnt = np.full((self._num_end_devices,), 0)
        self._recovered = np.full((self._num_end_devices,), False)

        # reset simulation step counter
        self._num_simulation_steps = 0

        # execute a first step, to get initial RSS values
        obs, _, _, _, infos = self.step({})

        return obs, infos

    def step(self, action_dict):
        # update end device configuration (SF and TP) as desired
        new_sf = np.full((self._num_end_devices,), np.nan)
        new_tp = np.full((self._num_end_devices,), np.nan)
        for agent_id, action in action_dict.items():
            new_sf[agent_id] = LoraModel.ALLOWED_SFS[action["sf"]]
            new_tp[agent_id] = LoraModel.ALLOWED_TPS[action["tp"]]
            # remember that update has been sent
            self._adr_ack_cnt[agent_id] = 0

        # apply changes
        self._model.sf = new_sf
        self._model.tp = new_tp

        # calculate returns
        obs = self._get_observations()
        ready_agents = list(obs.keys())
        rewards = self._get_rewards(ready_agents)
        terminateds = {"__all__": self._num_simulation_steps >= self._max_simulation_steps}
        truncateds = {"__all__": False}
        info = {agent_id: {} for agent_id in ready_agents}

        return obs, rewards, terminateds, truncateds, info

    @property
    def mean_pdr(self):
        return np.mean(self._model.pdr)
    
    @property
    def mean_ee(self):
        return np.mean(self._model.ee)

    @property
    def below_pdr_thr(self):
        return np.mean(self._model.pdr / self._model.max_pdr < self._pdr_threshold)

    def _get_packet_history(self) -> dict[int, list[list[float]]]:
        # determine end devices from which 'self._history_size' packets have been received
        nan_mask = np.isnan(self._packet_history)
        packet_history_full_mask = ~np.any(nan_mask, axis=(1, 2))
        # extract value, SF and TP for only these end devices
        packet_history_filtered = self._packet_history[packet_history_full_mask]
        # get agent IDs of these end devices
        ready_agent_ids = np.nonzero(packet_history_full_mask)[0]
        # reshape the array to flatten the inner two dimensions
        if packet_history_filtered.size > 0:
            packet_history_filtered = packet_history_filtered.transpose(0, 2, 1).reshape(
                (packet_history_filtered.shape[0], -1)
            )

        return {agent_id: packet_history_filtered[i] for i, agent_id in enumerate(ready_agent_ids)}

    @classmethod
    def _scale(cls, values: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
        return np.where(
            values == -np.inf,
            -1.0,
            (np.clip(values, limits[0], limits[1]) - limits[0]) / (limits[1] - limits[0]),
        )

    @classmethod
    def _scale_rss(cls, values: np.ndarray) -> np.ndarray:
        return cls._scale(values, cls.SCALE_LIMITS_RSS)

    @classmethod
    def _scale_snr(cls, values: np.ndarray) -> np.ndarray:
        return cls._scale(values, cls.SCALE_LIMITS_SNR)

    @classmethod
    def _scale_sf(cls, values: np.ndarray) -> np.ndarray:
        return cls._scale(values, cls.SCALE_LIMITS_SF)

    @classmethod
    def _scale_tp(cls, values: np.ndarray) -> np.ndarray:
        return cls._scale(values, cls.SCALE_LIMITS_TP)

    @classmethod
    def _scale_pdr_threshold(cls, values: np.ndarray) -> np.ndarray:
        return cls._scale(values, cls.SCALE_LIMITS_PDR_THRESHOLD)

    def _scale_sf_counts(self, values: np.ndarray) -> np.ndarray:
        return self._scale(values, (0, self._num_end_devices))

    def _update_packet_history(self, values: np.ndarray, sfs: np.ndarray, tps: np.ndarray):
        # determine end devices for which at least one packet has been received (across all gateways)
        valid_end_devices = np.any(values != -np.inf, axis=1)
        # find position in value/SF/TP memory to store new values (first unused)
        nan_mask = np.isnan(self._packet_history)
        first_nan_indices = np.argmax(nan_mask, axis=2)
        rows, cols = np.indices((self._num_end_devices, self._num_gateways + 2))
        nan_present_mask = nan_mask[rows, cols, first_nan_indices]
        # combine both masks to update unused positions in value/SF/TP memory with values from end devices that transmitted packets successfully
        valid_nan_present_mask = nan_present_mask & valid_end_devices[:, np.newaxis]

        # update value/SF/TP history and scale values
        scale_values = self._scale_rss if self._measured_value == "rss" else self._scale_snr
        self._packet_history[
            rows[valid_nan_present_mask],
            cols[valid_nan_present_mask],
            first_nan_indices[valid_nan_present_mask],
        ] = np.hstack(
            (
                scale_values(
                    values[valid_nan_present_mask[:, :-2]].reshape(-1, self._num_gateways)
                ),
                self._scale_sf(sfs[valid_nan_present_mask[:, -2]][:, np.newaxis]),
                self._scale_tp(tps[valid_nan_present_mask[:, -1]][:, np.newaxis]),
            )
        ).flatten()

    def _reset_packet_history(self, agent_ids: list[int]):
        # clear value/SF/TP history for desired agents
        for agent_id in agent_ids:
            self._packet_history[agent_id, :, :] = np.nan

    def _get_random_end_device_positions(self) -> np.ndarray:
        x = self.rng.uniform(*self._placement_limits, self._num_end_devices)
        y = self.rng.uniform(*self._placement_limits, self._num_end_devices)
        pos_end_devices = np.column_stack((x, y))

        return pos_end_devices

    def _get_gateway_positions(self) -> np.ndarray:
        center = np.mean(self._placement_limits)
        if self._num_gateways == 1:
            pos_gateways = np.array([[center, center]])
        else:
            angles = np.linspace(0, 2 * np.pi, self._num_gateways, endpoint=False)
            x = self._gateway_placement_radius * np.cos(angles) + center
            y = self._gateway_placement_radius * np.sin(angles) + center
            pos_gateways = np.column_stack((x, y))

        return pos_gateways

    def _get_observations(self):
        # run simulation model until value/SF/TP history is completely filled for at least one end device
        while not len(packets := self._get_packet_history()):
            # update simulation lifetime
            self._num_simulation_steps += 1
            # recovery mechanism as described in: https://learn.semtech.com/mod/book/view.php?id=174&chapterid=162
            # initially increase TP to allowed maximum
            recovery_mask_tp = self._adr_ack_cnt == self._adr_ack_limit + self._adr_ack_delay
            if recovery_mask_tp.any():
                self._model.tp = np.where(
                    recovery_mask_tp, np.max(self._model.ALLOWED_TPS), self._model.tp
                )
            # thereafter start increasing SF up to allowed maximum
            recovery_mask_sf = (
                (self._adr_ack_cnt - self._adr_ack_limit) % self._adr_ack_delay == 0
            ) & (self._adr_ack_cnt - self._adr_ack_limit - self._adr_ack_delay > 0)
            if recovery_mask_sf.any():
                self._model.sf = np.where(
                    recovery_mask_sf,
                    np.minimum(self._model.sf + 1, np.max(self._model.ALLOWED_SFS)),
                    self._model.sf,
                )
            # measure actual values
            if self._measured_value == "rss":
                self._update_packet_history(self._model.rss, self._model.sf, self._model.tp)
            elif self._measured_value == "snr":
                self._update_packet_history(
                    self._model.calculate_snr(self._model.rss), self._model.sf, self._model.tp
                )
            else:
                raise ValueError(f"Measured value '{self._measured_value}' not allowed")
            # increase counter for sent uplink messages without receiving an ADR packet
            self._adr_ack_cnt += 1
            # reset counter for sent uplink messages without receiving an ADR packet for all
            # end devices above a certain counter threshold from which at least one uplink message has been received
            # assume that downlink message containing SF/TP information can be received by end device if uplink
            # message has been received
            received_uplink_message = np.all(self._model.rss == -np.inf, axis=1)
            adr_ack_req = self._adr_ack_cnt >= self._adr_ack_limit
            self._adr_ack_cnt[received_uplink_message & adr_ack_req] = 0

        self._reset_packet_history(packets.keys())

        # get SF counts and scale
        sf_counts = np.array(
            [(self._model.sf == sf).sum() for sf in self._model.ALLOWED_SFS], dtype=np.float32
        )
        sf_counts = self._scale_sf_counts(sf_counts)

        # get PDR thresholds and scale
        pdr_threshold = self._scale_pdr_threshold(self._pdr_threshold)

        # combine observations
        observations = {}
        for agent_id, packets_of_agent in packets.items():
            observation = np.append(packets_of_agent, sf_counts)
            observations[agent_id] = np.append(observation, pdr_threshold[agent_id])

        return observations

    @property
    def all_rewards(self) -> np.ndarray:
        # reward based on achieved scaled EE
        # EE is assumed to not exceed 16bits/mJ as determined empirically with distance=0, SF=7, TP=2
        assumed_max_ee = 16
        all_rewards = self._model.ee / assumed_max_ee
        # penalize if PDR is too low in respect to maximally achievable PDR
        all_rewards = np.where(
            (self._model.pdr / self._model.max_pdr) >= self._pdr_threshold, all_rewards, 0
        )
        return all_rewards

    @property
    def mean_reward(self) -> float:
        return np.mean(self.all_rewards)

    def _get_rewards(self, agent_ids: list[int]) -> dict[int, float]:
        # return rewards only for ready agents
        all_rewards = self.all_rewards
        rewards = {}
        for agent_id in agent_ids:
            rewards[agent_id] = all_rewards[agent_id]
            self._recovered[agent_id] = False

        return rewards
