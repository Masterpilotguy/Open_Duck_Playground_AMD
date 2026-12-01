import playground.common.jax_compat  # noqa: F401
"""Runs training and evaluation loop for Open Duck Mini V2."""

import argparse

from playground.common import randomize
from playground.common.runner import BaseRunner
from playground.my_duck_mini import joystick, standing


class OpenDuckMiniV2Runner(BaseRunner):

    def __init__(self, args):
        super().__init__(args)
        available_envs = {
            "joystick": (joystick, joystick.Joystick),
            "standing": (standing, standing.Standing),
        }
        if args.env not in available_envs:
            raise ValueError(f"Unknown env {args.env}")

        self.env_file = available_envs[args.env]

        self.env_config = self.env_file[0].default_config()
        self.env = self.env_file[1](task=args.task)
        self.eval_env_spec = (
            self.env_file[0].__name__,
            self.env_file[1].__name__,
            {"task": args.task},
        )
        self.randomizer = randomize.domain_randomize
        self.randomizer_spec = (randomize.__name__, "domain_randomize")
        if not self.use_async_cpu_eval:
            self.eval_env = self.env_file[1](task=args.task)
        self.action_size = self.env.action_size
        self.obs_size = int(
            self.env.observation_size["state"][0]
        )  # 0: state 1: privileged_state
        self.restore_checkpoint_path = args.restore_checkpoint_path
        print(f"Observation size: {self.obs_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Open Duck Mini Runner Script")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints",
        help="Where to save the checkpoints",
    )
    parser.add_argument("--num_timesteps", type=int, default=300000000)
    parser.add_argument(
        "--num_evals",
        type=int,
        default=None,
        help="Number of evaluation checkpoints during training (default: auto-scaled based on timesteps)",
    )
    parser.add_argument("--env", type=str, default="joystick", help="env")
    parser.add_argument("--task", type=str, default="flat_terrain", help="Task to run")
    parser.add_argument(
        "--restore_checkpoint_path",
        type=str,
        default=None,
        help="Resume training from this checkpoint",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.0003,
        help="PPO learning rate (default: 0.0003)",
    )
    parser.add_argument(
        "--entropy_cost",
        type=float,
        default=0.005,
        help="PPO entropy cost (default: 0.005)",
    )
    parser.add_argument(
        "--max_pending_checkpoints",
        type=int,
        default=4,
        help="Maximum number of checkpoints buffered in RAM awaiting async disk write (default: 4)",
    )
    parser.add_argument(
        "--num_eval_envs",
        type=int,
        default=64,
        help="Number of parallel evaluation environments (default: 64)",
    )
    parser.add_argument(
        "--sync_eval",
        action="store_true",
        default=False,
        help="Disable async CPU evaluation and run synchronous GPU evaluation instead",
    )
    # parser.add_argument(
    #     "--debug", action="store_true", help="Run in debug mode with minimal parameters"
    # )
    args = parser.parse_args()

    runner = OpenDuckMiniV2Runner(args)

    runner.train()


if __name__ == "__main__":
    main()
