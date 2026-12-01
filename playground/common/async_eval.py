"""Asynchronous CPU-offloaded evaluation worker for Brax PPO training.

Spawns a dedicated CPU-only JAX subprocess so MJX evaluation rollouts run
concurrently on CPU without blocking GPU training or allocating GPU VRAM.
"""

from __future__ import annotations

import atexit
import multiprocessing
import os
import queue
import threading
import traceback
import weakref
from typing import Any, Callable

import numpy as np


def _to_pure_numpy_pytree(tree: Any) -> Any:
    """Convert any JAX array or NumPy scalar leaves to plain NumPy ndarrays.

    This ensures nothing pickled onto a multiprocessing Queue carries ROCm/CUDA
    JAX array metadata into the CPU worker process.
    """
    # Lazy import so the spawned CPU worker can import this module and set
    # JAX_PLATFORMS=cpu before jax is ever imported.
    import jax

    return jax.tree_util.tree_map(
        lambda x: np.asarray(x) if isinstance(x, (jax.Array, np.generic)) else x,
        tree,
    )


def _eval_worker_main(
    config: dict[str, Any],
    task_queue: Any,
    result_queue: Any,
) -> None:
    """Entry point for the spawned CPU-only evaluation subprocess."""
    import os

    # Force CPU backend BEFORE importing jax so ROCm/CUDA is never touched.
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = ""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    try:
        import functools
        import importlib

        import playground.common.jax_compat  # noqa: F401
        import jax as worker_jax
        import jax.numpy as jnp

        worker_devices = worker_jax.devices()
        if not worker_devices or any(d.platform != "cpu" for d in worker_devices):
            raise RuntimeError(
                f"AsyncCpuEvaluator worker expected CPU JAX backend, got {worker_devices}"
            )

        cache_dir = config.get("cpu_cache_dir", ".tmp/jax_cache_cpu")
        os.makedirs(cache_dir, exist_ok=True)
        worker_jax.config.update("jax_compilation_cache_dir", cache_dir)
        worker_jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        worker_jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

        from brax.training import acting
        from brax.training.acme import running_statistics
        from brax.training.agents.ppo import networks as ppo_networks
        from mujoco_playground import wrapper

        env_mod = importlib.import_module(config["env_module"])
        env_cls = getattr(env_mod, config["env_class"])
        env = env_cls(**dict(config.get("env_kwargs") or {}))

        randomization_fn = None
        if config.get("randomizer_module") and config.get("randomizer_fn_name"):
            rand_mod = importlib.import_module(config["randomizer_module"])
            randomization_fn = getattr(rand_mod, config["randomizer_fn_name"])

        num_eval_envs = int(config["num_eval_envs"])
        episode_length = int(config["episode_length"])
        action_repeat = int(config["action_repeat"])
        deterministic_eval = bool(config.get("deterministic_eval", False))
        seed = int(config.get("seed", 0))

        key = worker_jax.random.PRNGKey(seed)
        _, eval_key = worker_jax.random.split(key)

        v_randomization_fn = None
        if randomization_fn is not None:
            randomization_rng = worker_jax.random.split(eval_key, num_eval_envs)
            v_randomization_fn = functools.partial(
                randomization_fn, rng=randomization_rng
            )

        wrapped_env = wrapper.wrap_for_brax_training(
            env,
            episode_length=episode_length,
            action_repeat=action_repeat,
            randomization_fn=v_randomization_fn,
        )

        normalize = (
            running_statistics.normalize
            if config.get("normalize_observations", True)
            else (lambda x, y: x)
        )
        network_factory_kwargs = dict(config.get("network_factory_kwargs") or {})
        ppo_network = ppo_networks.make_ppo_networks(
            env.observation_size,
            env.action_size,
            preprocess_observations_fn=normalize,
            **network_factory_kwargs,
        )
        make_policy = ppo_networks.make_inference_fn(ppo_network)

        evaluator = acting.Evaluator(
            wrapped_env,
            functools.partial(make_policy, deterministic=deterministic_eval),
            num_eval_envs=num_eval_envs,
            episode_length=episode_length,
            action_repeat=action_repeat,
            key=eval_key,
        )
    except BaseException:  # noqa: BLE001
        result_queue.put((-1, "", None, traceback.format_exc()))
        return

    while True:
        item = task_queue.get()
        if item is None:
            break

        step, checkpoint_path, raw_policy_params = item
        try:
            policy_params = worker_jax.tree_util.tree_map(
                lambda x: jnp.asarray(x) if isinstance(x, (np.ndarray, np.generic)) else x,
                raw_policy_params,
            )
            metrics = evaluator.run_evaluation(policy_params, {})
            metrics_py = {k: float(v) for k, v in metrics.items()}
            result_queue.put((step, checkpoint_path, metrics_py, None))
        except BaseException:  # noqa: BLE001
            result_queue.put((step, checkpoint_path, None, traceback.format_exc()))


def _atexit_close(eval_ref: weakref.ReferenceType[AsyncCpuEvaluator]) -> None:
    evaluator = eval_ref()
    if evaluator is not None:
        evaluator.close(wait=False)


class AsyncCpuEvaluator:
    """Manages a spawned CPU-only JAX process for asynchronous policy evaluation."""

    def __init__(
        self,
        worker_config: dict[str, Any],
        on_result: Callable[[int, str, dict[str, float]], None],
        max_pending: int = 4,
    ) -> None:
        if max_pending < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")

        self._worker_config = dict(worker_config)
        self._on_result = on_result
        self._max_pending = max_pending

        self._mp_ctx = multiprocessing.get_context("spawn")
        self._task_queue = self._mp_ctx.Queue(maxsize=max_pending)
        self._result_queue = self._mp_ctx.Queue()

        self._cond = threading.Condition()
        self._pending = 0
        self._closed = False
        self._worker_dead = False
        self._stop_collector = threading.Event()
        self._errors: list[tuple[int, str, str]] = []

        self._worker = self._mp_ctx.Process(
            target=_eval_worker_main,
            args=(self._worker_config, self._task_queue, self._result_queue),
            name="AsyncCpuEvalWorker",
            daemon=False,
        )
        # Set CPU-only JAX env vars before spawning so even when multiprocessing
        # re-imports __main__ (e.g. runner.py), the child never touches ROCm/CUDA.
        prev_platforms = os.environ.get("JAX_PLATFORMS")
        prev_xla_flags = os.environ.get("XLA_FLAGS")
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = ""
        try:
            self._worker.start()
        finally:
            if prev_platforms is None:
                os.environ.pop("JAX_PLATFORMS", None)
            else:
                os.environ["JAX_PLATFORMS"] = prev_platforms
            if prev_xla_flags is None:
                os.environ.pop("XLA_FLAGS", None)
            else:
                os.environ["XLA_FLAGS"] = prev_xla_flags

        self._collector = threading.Thread(
            target=self._collector_loop,
            name="AsyncCpuEvalCollector",
            daemon=True,
        )
        self._collector.start()

        self._atexit_cb = lambda ref=weakref.ref(self): _atexit_close(ref)
        atexit.register(self._atexit_cb)

    @property
    def max_pending(self) -> int:
        return self._max_pending

    @property
    def pending_count(self) -> int:
        with self._cond:
            return self._pending

    @property
    def is_closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def errors(self) -> list[tuple[int, str, str]]:
        with self._cond:
            return list(self._errors)

    def enqueue(self, step: int, checkpoint_path: str, host_params: Any) -> None:
        """Queue a policy snapshot (normalizer + policy MLP) for CPU evaluation."""
        with self._cond:
            if self._closed:
                raise RuntimeError(
                    "Cannot enqueue evaluation: AsyncCpuEvaluator is closed."
                )
            if self._worker_dead or not self._worker.is_alive():
                self._worker_dead = True
                self._cond.notify_all()
                print(
                    f"[AsyncCpuEvaluator] Worker process is not alive; "
                    f"skipping CPU eval for step {step}."
                )
                return

        # Only send (normalizer_params, policy_params) — skip value network (~0.9 MiB).
        policy_pair = _to_pure_numpy_pytree((host_params[0], host_params[1]))
        item = (int(step), str(checkpoint_path), policy_pair)

        with self._cond:
            self._pending += 1

        try:
            try:
                self._task_queue.put_nowait(item)
            except queue.Full:
                print(
                    f"[AsyncCpuEvaluator] Queue full (max_pending={self._max_pending}); "
                    f"applying backpressure until a CPU eval finishes (step {step})."
                )
                self._task_queue.put(item)
        except BaseException:
            with self._cond:
                self._pending = max(0, self._pending - 1)
                self._cond.notify_all()
            raise

    def flush(self, timeout: float | None = None) -> bool:
        """Wait until all enqueued evaluations have completed and callbacks ran.

        Returns True if all pending evaluations finished, False on timeout or
        if the worker process died unexpectedly.
        """
        with self._cond:
            if timeout is None:
                while self._pending > 0 and not self._worker_dead:
                    self._cond.wait(timeout=0.5)
            else:
                import time

                deadline = time.monotonic() + timeout
                while self._pending > 0 and not self._worker_dead:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=min(remaining, 0.5))
            return self._pending == 0 and not self._worker_dead

    def close(self, wait: bool = True, join_timeout: float = 15.0) -> None:
        """Flush pending evaluations (if wait=True) and terminate the worker cleanly."""
        with self._cond:
            if self._closed:
                return
            self._closed = True

        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass

        if wait:
            self.flush()

        # Send stop sentinel if worker is still alive.
        if self._worker.is_alive():
            try:
                self._task_queue.put(None, timeout=2.0)
            except Exception:
                pass
            self._worker.join(timeout=join_timeout)
            if self._worker.is_alive():
                print(
                    "[AsyncCpuEvaluator] Worker did not exit in time; terminating."
                )
                self._worker.terminate()
                self._worker.join(timeout=5.0)
                if self._worker.is_alive():
                    self._worker.kill()
                    self._worker.join(timeout=2.0)

        self._stop_collector.set()
        if self._collector.is_alive():
            self._collector.join(timeout=5.0)

        for q in (self._task_queue, self._result_queue):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass

    def _collector_loop(self) -> None:
        while not self._stop_collector.is_set():
            try:
                result = self._result_queue.get(timeout=0.25)
            except queue.Empty:
                if not self._worker.is_alive():
                    # Drain any last item that might have raced with exit.
                    try:
                        result = self._result_queue.get_nowait()
                    except queue.Empty:
                        with self._cond:
                            if not self._closed:
                                self._worker_dead = True
                                self._cond.notify_all()
                        break
                else:
                    continue
            except (EOFError, OSError, ValueError):
                break

            step, checkpoint_path, metrics_dict, error_str = result
            if error_str is not None:
                with self._cond:
                    self._errors.append((step, checkpoint_path, error_str))
                if step == -1:
                    print(
                        "[AsyncCpuEvaluator] ERROR initializing CPU eval worker:\n"
                        f"{error_str}"
                    )
                    with self._cond:
                        self._worker_dead = True
                        self._cond.notify_all()
                    break
                else:
                    print(
                        f"[AsyncCpuEvaluator] ERROR evaluating step {step} "
                        f"({checkpoint_path}):\n{error_str}"
                    )
            else:
                try:
                    self._on_result(step, checkpoint_path, metrics_dict)
                except BaseException:  # noqa: BLE001
                    print(
                        f"[AsyncCpuEvaluator] ERROR in on_result callback for step {step}:"
                    )
                    traceback.print_exc()

            with self._cond:
                self._pending = max(0, self._pending - 1)
                self._cond.notify_all()
