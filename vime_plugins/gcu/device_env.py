"""What an Enflame GCU child process needs in its environment.

Reached through ``GCUAccelerator.device_env_qualname()``. Nothing here
imports ``torch_gcu``: these build an environment for a process that has not
started yet.

The GCU runtime selects devices with ``TOPS_VISIBLE_DEVICES``;
``CUDA_VISIBLE_DEVICES`` has no effect on which cards a process sees. The
caller of :func:`serving_subprocess_env` has already written the CUDA and HIP
variables for its own devices, so this module replaces them with the GCU one
rather than leaving two device sets in the same environment.

Launch-time variables (the vendor migration switches, ECCL socket interface)
have to be exported before ``ray start`` so the raylet and every actor it
spawns inherit them, which is before any of this runs, so the run script owns
them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def train_actor_env(args: Any, env_vars: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment a training actor needs beyond what the caller already set.

    The training actor picks its card with ``LOCAL_RANK`` (resolved through
    ``GCUAccelerator.visible_devices_env``), so nothing has to be added here.
    """
    return dict(env_vars or {})


def engine_actor_env(args: Any, env_vars: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment a serving engine actor needs."""
    return dict(env_vars or {})


def serving_subprocess_env(base_env: Mapping[str, str], *, visible_devices: str, colocate: bool) -> dict[str, str]:
    """Environment the serving subprocess needs, given its device selection."""
    env = dict(base_env)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("HIP_VISIBLE_DEVICES", None)
    env["TOPS_VISIBLE_DEVICES"] = visible_devices
    return env
