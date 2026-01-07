from adr import BADR, EU863870RegionalParams
from flora_env import FloraEnv, flora_messages

if __name__ == "__main__":
    NUM_AGENTS = 100
    ADR_WINDOW_SIZE = 1

    env = FloraEnv(
        {
            "num_agents": NUM_AGENTS,
            "socketserver_host": "localhost",
            "socketserver_port": 9999,
            "min_messages_per_step": 1,
            "max_messages_per_step": ADR_WINDOW_SIZE,
        }
    )

    env.reset()

    policies: dict[int, BADR] = {
        agent: BADR(EU863870RegionalParams) for agent in env.get_agent_ids()
    }

    done = False

    n_steps = 0
    actions = {}

    while not done:
        obs, _, term, _, _ = env.step(actions)

        for agent_id in obs:
            for message in obs[agent_id]:
                if isinstance(message, flora_messages.ReceivedPacketMessage):
                    policies[agent_id].add_snr_measurement(message.snir, message.sf)

        for agent_id in policies:
            action = {
                "send_adr": True,
                "spread_factor": policies[agent_id].spreading_factor,
                "transmission_power": policies[agent_id].transmission_power,
            }
            actions[agent_id] = action

        n_steps += 1

        done = term["__all__"]

    env.socketserver.stop()

    print(f"Number of steps: {n_steps}")
