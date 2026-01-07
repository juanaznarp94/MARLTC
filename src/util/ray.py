import argparse
import os
from typing import Dict, Optional, Union

import ray
import ray.rllib
import ray.rllib.algorithms
import torch
from ray import air, tune


def run_experiment(
    base_config: ray.rllib.algorithms.AlgorithmConfig,
    num_agents: int,
    num_iters: int,
    num_steps: int,
    working_dir: os.PathLike = None
) -> tune.ResultGrid:
    if working_dir:
      ray.init(runtime_env={"working_dir": str(working_dir)}, ignore_reinit_error=True)
    else:
      ray.init(ignore_reinit_error=True)

    stop = {
        "training_iteration": num_iters,
        "timesteps_total": num_steps,
    }

    from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner
    from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner

    # Extend the `base_config`
    config = (
        base_config.framework("torch")
        .experimental(_enable_new_api_stack=True)
        .rollouts(
            num_rollout_workers=1,
            env_runner_cls=(SingleAgentEnvRunner if num_agents == 0 else MultiAgentEnvRunner),
        )
        .resources(
            num_gpus_per_learner_worker=1 if torch.cuda.is_available() else 0,
            num_cpus_for_local_worker=1,
        )
    )

    callbacks = None

    progress_reporter = None
    # Use better ProgressReporter for multi-agent cases: List individual policy rewards.
    if num_agents > 0:
        progress_reporter = tune.CLIReporter(
            metric_columns={
                **{
                    "training_iteration": "iter",
                    "time_total_s": "total time (s)",
                    "timesteps_total": "ts",
                    "sampler_results/episode_reward_mean": "combined reward",
                },
                **{f"policy_reward_mean/{pid}": f"reward {pid}" for pid in config.policies},
            },
        )

    # TODO: check this
    # Force Tuner to use old progress output as the new one silently ignores our custom
    # `CLIReporter`.
    os.environ["RAY_AIR_NEW_OUTPUT"] = "0"

    results = tune.Tuner(
        config.algo_class,
        param_space=config,
        run_config=air.RunConfig(
            stop=stop,
            verbose=2,
            callbacks=callbacks,
            checkpoint_config=air.CheckpointConfig(),
            progress_reporter=progress_reporter,
        ),
        tune_config=tune.TuneConfig(),
    ).fit()

    return results
