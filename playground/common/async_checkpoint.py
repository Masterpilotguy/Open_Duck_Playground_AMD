"""Non-blocking RAM-offloaded Orbax checkpoint saver."""

from __future__ import annotations

import atexit
import queue
import threading
import traceback
import weakref
from typing import Any, Callable

from flax.training import orbax_utils
import jax
import numpy as np
from orbax import checkpoint as ocp

_STOP_SENTINEL = object()


def _snapshot_to_host(params: Any) -> Any:
    """Copy a PyTree of JAX/NumPy arrays into an isolated host-RAM snapshot."""
    host_params = jax.device_get(params)
    return jax.tree_util.tree_map(
        lambda x: np.array(x, copy=True) if isinstance(x, np.ndarray) else x,
        host_params,
    )


def _atexit_close(saver_ref: weakref.ReferenceType[AsyncCheckpointSaver]) -> None:
    saver = saver_ref()
    if saver is not None:
        saver.close()


class AsyncCheckpointSaver:
    """Background CPU worker that persists Orbax PyTree checkpoints off-thread.

    Calling :meth:`enqueue` performs a fast device-to-host snapshot on the
    calling thread and hands the host-RAM copy to a single dedicated worker
    thread via a bounded queue, allowing GPU training to continue without
    blocking on disk I/O or Orbax serialization.
    """

    def __init__(
        self,
        max_pending: int = 4,
        checkpointer_factory: Callable[[], Any] | None = None,
    ) -> None:
        if max_pending < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")

        self._max_pending = max_pending
        self._checkpointer_factory = checkpointer_factory or ocp.PyTreeCheckpointer
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_pending)
        self._state_lock = threading.Lock()
        self._closed = False
        self._errors_lock = threading.Lock()
        self._errors: list[tuple[str, int | None, BaseException]] = []

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="AsyncCheckpointSaver",
            daemon=False,
        )
        self._worker.start()

        self._atexit_cb = lambda ref=weakref.ref(self): _atexit_close(ref)
        atexit.register(self._atexit_cb)

    @property
    def max_pending(self) -> int:
        return self._max_pending

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    @property
    def is_closed(self) -> bool:
        with self._state_lock:
            return self._closed

    @property
    def errors(self) -> list[tuple[str, int | None, BaseException]]:
        with self._errors_lock:
            return list(self._errors)

    def enqueue(self, path: str, params: Any, step: int | None = None) -> Any:
        """Snapshot ``params`` to host RAM and queue it for background saving.

        Returns the host-RAM snapshot so callers can retain it (e.g. as
        ``latest_params`` / ``best_params``) without pinning GPU VRAM.
        """
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Cannot enqueue checkpoint: AsyncCheckpointSaver is closed.")

        host_params = _snapshot_to_host(params)
        item = (str(path), host_params, step)

        try:
            self._queue.put_nowait(item)
        except queue.Full:
            step_str = f" (step {step})" if step is not None else ""
            print(
                f"[AsyncCheckpointSaver] Queue full (max_pending={self._max_pending}); "
                f"applying backpressure until a background save finishes{step_str}: {path}"
            )
            self._queue.put(item)

        return host_params

    def flush(self, raise_on_error: bool = False) -> None:
        """Block until all currently queued checkpoints have finished saving."""
        self._queue.join()
        if raise_on_error:
            self._raise_if_errors()

    def close(self, raise_on_error: bool = False) -> None:
        """Flush pending checkpoints, stop the worker thread, and release resources.

        Safe to call multiple times (idempotent).
        """
        with self._state_lock:
            if self._closed:
                should_stop = False
            else:
                self._closed = True
                should_stop = True

        if should_stop:
            try:
                atexit.unregister(self._atexit_cb)
            except Exception:
                pass

            # Wait for all enqueued saves to finish before sending stop sentinel.
            self._queue.join()
            self._queue.put(_STOP_SENTINEL)
            self._worker.join()

        if raise_on_error:
            self._raise_if_errors()

    def _raise_if_errors(self) -> None:
        errors = self.errors
        if errors:
            path, step, exc = errors[-1]
            raise RuntimeError(
                f"Background checkpoint save failed ({len(errors)} error(s); "
                f"last failure at step={step}, path={path}): {exc}"
            ) from exc

    def _worker_loop(self) -> None:
        checkpointer = self._checkpointer_factory()
        try:
            while True:
                item = self._queue.get()
                if item is _STOP_SENTINEL:
                    self._queue.task_done()
                    break

                path, host_params, step = item
                try:
                    save_args = orbax_utils.save_args_from_target(host_params)
                    checkpointer.save(
                        path,
                        host_params,
                        force=True,
                        save_args=save_args,
                    )
                except BaseException as exc:  # noqa: BLE001
                    with self._errors_lock:
                        self._errors.append((path, step, exc))
                    step_str = f" (step {step})" if step is not None else ""
                    print(
                        f"[AsyncCheckpointSaver] ERROR saving checkpoint{step_str} to {path}: {exc}"
                    )
                    traceback.print_exc()
                finally:
                    self._queue.task_done()
        finally:
            if hasattr(checkpointer, "close"):
                try:
                    checkpointer.close()
                except Exception:
                    traceback.print_exc()
