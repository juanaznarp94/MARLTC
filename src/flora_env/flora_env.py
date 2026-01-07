from threading import Event

from gymnasium.spaces import Box, Dict, Discrete, MultiBinary
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from . import flora_messages
from .flora_socketserver import SocketServer
from .utils import AgentIDToMACBiDict


class FloraEnv(MultiAgentEnv):
    def __init__(self, config):
        super().__init__()
        self._agent_ids = {i for i in range(config["num_agents"])}
        self._agent_id_to_mac_bidict = AgentIDToMACBiDict()

        # training configuration
        self.min_messages_per_step = config["min_messages_per_step"]
        self.max_messages_per_step = config["max_messages_per_step"]

        # socket server configuration
        self._socket_server_config = {
            "host": config["socketserver_host"],
            "port": config["socketserver_port"],
            "messages_per_step": config["max_messages_per_step"],
        }
        self._data_from_simulation: dict[str, list[flora_messages.InMessage]] = {}
        self._data_to_simulation: dict[str, flora_messages.OutMessage] = {}
        self._wait_for_simulation, self._run_simulation = Event(), Event()
        self.socketserver = SocketServer(
            self._socket_server_config,
            self._data_from_simulation,
            self._data_to_simulation,
            self._wait_for_simulation,
            self._run_simulation,
        )

        # gym spaces
        # self.observation_space = Dict(
        #    {
        #        "snir": Box(
        #            low=-100.0, high=100.0, shape=(config["messages_per_step"],), dtype=float
        #        ),
        #        "spread_factor": Discrete(6, start=7),
        #        "transmission_power": Discrete(15, start=2),
        #    }
        # )
        self.action_space = Dict(
            {
                "send_adr": MultiBinary(1),
                "spread_factor": Discrete(6, start=7),
                "transmission_power": Discrete(15, start=2),
            }
        )

    def reset(self, *, seed=None, options=None):
        # reset communication objects with socketserver
        for k in list(self._data_from_simulation.keys()):
            self._data_from_simulation.pop(k)
        for k in list(self._data_to_simulation.keys()):
            self._data_to_simulation.pop(k)

        # start socketserver
        self.socketserver.start()
        print("Server started")

        # wait until all nodes have initiated communication
        while len(self._agent_id_to_mac_bidict) < len(self._agent_ids):
            self._wait_for_simulation.wait()
            self._wait_for_simulation.clear()

            # assign MAC addresses to agents
            for mac_adress in list(self._data_from_simulation.keys()):
                if mac_adress not in self._agent_id_to_mac_bidict:
                    self._agent_id_to_mac_bidict[mac_adress] = list(self._agent_ids)[
                        len(self._agent_id_to_mac_bidict)
                    ]
                if not isinstance(
                    self._data_from_simulation.pop(mac_adress)[0], flora_messages.HelloMessage
                ):
                    raise ConnectionError(
                        "Received messages before node initialization has completed"
                    )

            self._run_simulation.set()

        return {}

    def step(self, action_dict):
        # update transmission parameters on simulation for all given agents
        for agent_id, transmission_parameters in action_dict.items():
            self._data_to_simulation[self._agent_id_to_mac_bidict[agent_id]] = (
                # set new transmission parameters if desired
                flora_messages.ADRResponseMessage(
                    transmission_parameters["spread_factor"],
                    transmission_parameters["transmission_power"],
                )
                if transmission_parameters["send_adr"]
                # set default message (do not adjust transmission parameters) otherwise
                else flora_messages.ADRResponseMessage()
            )
        self._run_simulation.set()

        # wait until simulation indicates new data again
        self._wait_for_simulation.wait()
        self._wait_for_simulation.clear()

        # setup return values
        obs = {}
        rewards = {}
        terminated = {}
        truncated = {}
        info = {}

        # check if simulation has finished
        if self._data_from_simulation.get("SimFinished") is not None:
            terminated["__all__"] = True
            truncated["__all__"] = False
        else:
            terminated["__all__"] = False
            truncated["__all__"] = False

            # find nodes that have received enough messages for new calculation of ADR parameters
            for node in list(self._data_from_simulation.keys()):
                messages = self._data_from_simulation[node]
                if len(messages) >= self.min_messages_per_step:
                    agent_id = self._agent_id_to_mac_bidict[node]

                    # get observations
                    obs[agent_id] = [
                        m for m in messages if isinstance(m, flora_messages.ReceivedPacketMessage)
                    ]
                    # get rewards
                    rewards[agent_id] = 0
                    # get termination
                    terminated[agent_id] = False
                    # get truncated
                    truncated[agent_id] = False

                    self._data_from_simulation.pop(node)

        return obs, rewards, terminated, truncated, info
