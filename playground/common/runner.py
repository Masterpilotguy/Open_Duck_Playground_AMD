"""
Defines a common runner between the different robots.
Inspired from https://github.com/kscalelabs/mujoco_playground/blob/master/playground/common/runner.py
"""

from pathlib import Path
import copy
import math
from abc import ABC
import argparse
import functools
from datetime import datetime
import threading
import time
from tensorboardX import SummaryWriter

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # suppress TF CUDA/info warnings
from brax.training.agents.ppo import networks as ppo_networks, train as ppo
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params
import jax
import optax

# Wrap optax.clip_by_global_norm to guard against any NaN gradients destroying policy weights
_orig_clip_by_global_norm = optax.clip_by_global_norm

def _safe_clip_by_global_norm(max_norm):
    return optax.chain(optax.zero_nans(), _orig_clip_by_global_norm(max_norm))

optax.clip_by_global_norm = _safe_clip_by_global_norm

from playground.common.async_checkpoint import AsyncCheckpointSaver
from playground.common.async_eval import AsyncCpuEvaluator


class BaseRunner(ABC):
    def __init__(self, args: argparse.Namespace) -> None:
        """Initialize the Runner class.

        Args:
            args (argparse.Namespace): Command line arguments.
        """
        self.args = args
        self.output_dir = args.output_dir
        self.output_dir = Path.cwd() / Path(self.output_dir)

        self.env_config = None
        self.env = None
        self.eval_env = None
        self.eval_env_spec = None
        self.randomizer = None
        self.randomizer_spec = None
        self.writer = SummaryWriter(log_dir=self.output_dir)
        self.action_size = None
        self.obs_size = None
        self.num_timesteps = args.num_timesteps
        self.restore_checkpoint_path = None
        self._metrics_lock = threading.Lock()
        self.use_async_cpu_eval = not getattr(args, "sync_eval", False)
        self.num_eval_envs = getattr(args, "num_eval_envs", 64)
        self.async_evaluator = None
        self._pending_eval_params = {}
        self.best_eval_reward = float("-inf")
        self.best_params = None
        self.best_step = 0
        self.latest_params = None
        self.latest_step = 0
        self.latest_checkpoint_path = ""
        self.checkpoint_saver = AsyncCheckpointSaver(
            max_pending=getattr(args, "max_pending_checkpoints", 4)
        )

        # CSV log for tracking checkpoint performance
        self.summary_csv_path = self.output_dir / "summary.csv"
        if not self.summary_csv_path.exists():
            try:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                with open(self.summary_csv_path, "w") as f:
                    f.write("step,eval_reward,reward_std,checkpoint_dir,is_best\n")
            except Exception:
                pass
        
        # CACHE STUFF
        os.makedirs(".tmp", exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", ".tmp/jax_cache")
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update(
            "jax_persistent_cache_enable_xla_caches",
            "xla_gpu_per_fusion_autotune_cache_dir",
        )
        os.environ["JAX_COMPILATION_CACHE_DIR"] = ".tmp/jax_cache"

    def _build_eval_worker_config(self) -> dict | None:
        if self.eval_env_spec is None:
            return None

        env_module, env_class, env_kwargs = self.eval_env_spec
        if self.randomizer_spec is not None:
            randomizer_module, randomizer_fn_name = self.randomizer_spec
        else:
            randomizer_module, randomizer_fn_name = None, None

        network_factory_kwargs = {}
        if "network_factory" in self.ppo_params:
            for k, v in dict(self.ppo_params.network_factory).items():
                network_factory_kwargs[k] = tuple(v) if isinstance(v, (list, tuple)) else v

        return {
            "env_module": env_module,
            "env_class": env_class,
            "env_kwargs": dict(env_kwargs or {}),
            "randomizer_module": randomizer_module,
            "randomizer_fn_name": randomizer_fn_name,
            "network_factory_kwargs": network_factory_kwargs,
            "normalize_observations": bool(
                self.ppo_training_params.get("normalize_observations", True)
            ),
            "normalize_observations_std_eps": float(
                self.ppo_training_params.get("normalize_observations_std_eps", 1e-6)
            ),
            "episode_length": int(self.ppo_training_params.get("episode_length", 1000)),
            "action_repeat": int(self.ppo_training_params.get("action_repeat", 1)),
            "num_eval_envs": int(self.num_eval_envs),
            "deterministic_eval": bool(
                self.ppo_training_params.get("deterministic_eval", False)
            ),
            "seed": int(self.ppo_training_params.get("seed", 0)),
        }

    def _on_async_eval_result(
        self, step: int, checkpoint_path: str, eval_metrics: dict
    ) -> None:
        with self._metrics_lock:
            host_params = self._pending_eval_params.pop(step, None)

            for metric_name, metric_value in eval_metrics.items():
                val = float(metric_value)
                if math.isfinite(val):
                    self.writer.add_scalar(metric_name, val, step)

            reward = float(eval_metrics.get("eval/episode_reward", float("-inf")))
            reward_std = float(eval_metrics.get("eval/episode_reward_std", 0.0))
            eval_time = float(eval_metrics.get("eval/epoch_eval_time", 0.0))
            eval_sps = float(eval_metrics.get("eval/sps", 0.0))

            print("-----------")
            print(
                f"[CPU Eval] STEP: {step} reward: {reward:.3f} reward_std: {reward_std:.3f} "
                f"({eval_time:.1f}s, {eval_sps:,.0f} SPS)"
            )

            is_best = False
            if step > 0 and reward > self.best_eval_reward:
                self.best_eval_reward = reward
                if host_params is not None:
                    self.best_params = host_params
                self.best_step = step
                is_best = True
                print(
                    f"★ New best evaluation reward: {reward:.3f}! "
                    "(Will export ONNX at end of run)"
                )

            try:
                with open(self.summary_csv_path, "a") as f:
                    f.write(
                        f"{step},{reward:.4f},{reward_std:.4f},{checkpoint_path},{is_best}\n"
                    )
            except Exception:
                pass

            print("-----------")

    def progress_callback(self, num_steps: int, metrics: dict) -> None:
        with self._metrics_lock:
            for metric_name, metric_value in metrics.items():
                # Convert to float, but watch out for 0-dim JAX arrays
                val = float(metric_value)
                if math.isfinite(val):
                    self.writer.add_scalar(metric_name, val, num_steps)

            if self.async_evaluator is not None:
                sps = metrics.get("training/sps")
                loss = metrics.get("training/total_loss")
                parts = [f"STEP: {num_steps}"]
                if sps is not None:
                    parts.append(f"training/sps: {float(sps):,.0f}")
                if loss is not None:
                    parts.append(f"total_loss: {float(loss):.4f}")
                print(" | ".join(parts) + " (CPU eval running asynchronously)")
                return

            reward = float(metrics.get("eval/episode_reward", float("-inf")))
            reward_std = float(metrics.get("eval/episode_reward_std", 0.0))

            print("-----------")
            print(f"STEP: {num_steps} reward: {reward:.3f} reward_std: {reward_std:.3f}")

            is_best = False
            # Record best evaluation reward (skip step 0 initial untrained state)
            if num_steps > 0 and reward > self.best_eval_reward:
                self.best_eval_reward = reward
                self.best_params = self.latest_params
                self.best_step = num_steps
                is_best = True
                print(
                    f"★ New best evaluation reward: {reward:.3f}! "
                    "(Will export ONNX at end of run)"
                )

            # Append to summary CSV
            try:
                with open(self.summary_csv_path, "a") as f:
                    f.write(
                        f"{num_steps},{reward:.4f},{reward_std:.4f},{self.latest_checkpoint_path},{is_best}\n"
                    )
            except Exception:
                pass

            print("-----------")

    def policy_params_fn(self, current_step, make_policy, params):
        # Save raw Orbax checkpoints asynchronously on a background CPU thread
        d = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        path = f"{self.output_dir}/{d}_{current_step}"
        print(f"Queuing checkpoint (step: {current_step}): {path}")
        host_params = self.checkpoint_saver.enqueue(path, params, step=current_step)

        # Store host-RAM snapshot of latest params for progress_callback / async eval
        with self._metrics_lock:
            self.latest_params = host_params
            self.latest_step = current_step
            self.latest_checkpoint_path = path
            if self.async_evaluator is not None:
                self._pending_eval_params[current_step] = host_params

        if self.async_evaluator is not None:
            self.async_evaluator.enqueue(current_step, path, host_params)

    def train(self) -> None:
        self.ppo_params = locomotion_params.brax_ppo_config(
            "BerkeleyHumanoidJoystickFlatTerrain"
        )  # TODO
        self.ppo_training_params = dict(self.ppo_params)
        # self.ppo_training_params["num_envs"] = 4096
        # self.ppo_training_params["num_timesteps"] = 150000000 * 20
        

        if "network_factory" in self.ppo_params:
            network_factory = functools.partial(
                ppo_networks.make_ppo_networks, **self.ppo_params.network_factory
            )
            del self.ppo_training_params["network_factory"]
        else:
            network_factory = ppo_networks.make_ppo_networks
        self.ppo_training_params["num_timesteps"] = self.num_timesteps

        # Scale num_evals dynamically based on num_timesteps if not explicitly passed
        num_evals = getattr(self.args, "num_evals", None)
        if num_evals is not None:
            self.ppo_training_params["num_evals"] = num_evals
        elif self.num_timesteps <= 2_000_000:
            self.ppo_training_params["num_evals"] = 2
        elif self.num_timesteps <= 5_000_000:
            self.ppo_training_params["num_evals"] = 3
        elif self.num_timesteps <= 20_000_000:
            self.ppo_training_params["num_evals"] = 5

        # Prevent Welford normalizer std → 0 (0/0 = NaN in obs normalization)
        self.ppo_training_params["normalize_observations_std_eps"] = 1e-6
        self.ppo_training_params["num_resets_per_eval"] = 0
        self.ppo_training_params["unroll_length"] = 20
        self.ppo_training_params["num_minibatches"] = 32
        self.ppo_training_params["num_updates_per_batch"] = 8
        self.ppo_training_params["num_envs"] = 16384
        # Brax requires (batch_size * num_minibatches) % num_envs == 0
        num_envs = self.ppo_training_params["num_envs"]
        self.ppo_training_params["batch_size"] = num_envs // self.ppo_training_params["num_minibatches"]
        self.ppo_training_params["learning_rate"] = getattr(self.args, "learning_rate", 0.0003)
        self.ppo_training_params["entropy_cost"] = getattr(self.args, "entropy_cost", 0.005)

        eval_worker_config = (
            self._build_eval_worker_config() if self.use_async_cpu_eval else None
        )
        if eval_worker_config is not None:
            self.ppo_training_params["run_evals"] = False
            # Brax still instantiates acting.Evaluator even with run_evals=False;
            # keep its unused GPU eval batch minimal (1 env) and pass a shallow
            # copy of self.env so BraxDomainRandomizationVmapWrapper mutating
            # self.env._mjx_model during train reset does not taint eval_env.
            self.ppo_training_params["num_eval_envs"] = 1
            train_eval_env = copy.copy(self.env)
            print(
                f"Async CPU evaluation enabled "
                f"({self.num_eval_envs} eval envs on CPU worker)."
            )
            self.async_evaluator = AsyncCpuEvaluator(
                eval_worker_config,
                on_result=self._on_async_eval_result,
                max_pending=getattr(self.args, "max_pending_checkpoints", 4),
            )
        else:
            self.ppo_training_params["num_eval_envs"] = self.num_eval_envs
            train_eval_env = self.eval_env

        print(f"PPO params: {self.ppo_training_params}")

        train_fn = functools.partial(
            ppo.train,
            **self.ppo_training_params,
            network_factory=network_factory,
            randomization_fn=self.randomizer,
            progress_fn=self.progress_callback,
            policy_params_fn=self.policy_params_fn,
            restore_checkpoint_path=self.restore_checkpoint_path,
        )

        start_time = time.perf_counter()
        try:
            _, params, _ = train_fn(
                environment=self.env,
                eval_env=train_eval_env,
                wrap_env_fn=wrapper.wrap_for_brax_training,
            )

            # Flush background checkpoints and async CPU evals before exporting ONNX
            self.checkpoint_saver.flush()
            if self.async_evaluator is not None:
                print("Waiting for pending async CPU evaluations to finish...")
                self.async_evaluator.flush()

            # Lazy-import ONNX exporter so TensorFlow is not loaded at startup
            from playground.common.export_onnx import export_onnx

            # Export models to ONNX at end of training
            d = datetime.now().strftime("%Y_%m_%d_%H%M%S")
            print("\n--> Exporting final trained policy to ONNX...")
            final_onnx_path = f"{self.output_dir}/{d}_{self.num_timesteps}_final.onnx"
            export_onnx(
                params,
                self.action_size,
                self.ppo_params,
                self.obs_size,
                output_path=final_onnx_path,
            )

            # Export best policy if recorded and different from final step
            with self._metrics_lock:
                best_params = self.best_params
                best_step = self.best_step
                best_eval_reward = self.best_eval_reward

            if best_params is not None and best_step != self.num_timesteps:
                print(
                    f"\n--> Exporting best policy "
                    f"(step: {best_step}, reward: {best_eval_reward:.3f}) to ONNX..."
                )
                best_onnx_path = f"{self.output_dir}/{d}_{best_step}_best.onnx"
                export_onnx(
                    best_params,
                    self.action_size,
                    self.ppo_params,
                    self.obs_size,
                    output_path=best_onnx_path,
                )
        finally:
            if self.async_evaluator is not None:
                self.async_evaluator.close()
            self.checkpoint_saver.close()
            self.writer.close()

        elapsed_time = time.perf_counter() - start_time
        overall_sps = self.num_timesteps / elapsed_time if elapsed_time > 0 else 0
        minutes, seconds = divmod(elapsed_time, 60)
        hours, minutes = divmod(minutes, 60)

        print("\n" + "=" * 60)
        print("Training Complete!")
        print(f"Total Timesteps: {self.num_timesteps:,}")
        if self.best_eval_reward > float("-inf"):
            print(f"Best Reward:     {self.best_eval_reward:.3f}")
        if hours > 0:
            print(
                f"Elapsed Time:    {int(hours)}h {int(minutes)}m {seconds:.2f}s ({elapsed_time:.2f}s)"
            )
        elif minutes > 0:
            print(
                f"Elapsed Time:    {int(minutes)}m {seconds:.2f}s ({elapsed_time:.2f}s)"
            )
        else:
            print(f"Elapsed Time:    {elapsed_time:.2f}s")
        print(f"Overall SPS:     {overall_sps:,.0f} steps/second")
        print("=" * 60 + "\n")
