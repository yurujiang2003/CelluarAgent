"""Docker helpers for SWE-Bench task environment.

Provides image-name resolution and a lightweight ``DockerSession`` that
manages the container lifecycle (start / exec / cleanup) for one
SWE-Bench instance at a time.

Docker interaction is modeled after mini-swe-agent's DockerEnvironment.
"""
from __future__ import annotations

import logging
import os
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

DOCKER_EXECUTABLE = os.getenv("SWEBENCH_DOCKER_EXECUTABLE", "docker")

DATASET_MAPPING: dict[str, str] = {
    "full": "princeton-nlp/SWE-Bench",
    "verified": "princeton-nlp/SWE-Bench_Verified",
    "lite": "princeton-nlp/SWE-Bench_Lite",
    "multimodal": "princeton-nlp/SWE-Bench_Multimodal",
    "multilingual": "swe-bench/SWE-Bench_Multilingual",
    "smith": "SWE-bench/SWE-smith",
    "_test": "klieret/swe-bench-dummy-test-dataset",
    "rebench": "nebius/SWE-rebench",
}


def _is_offline() -> bool:
    """Return True when SWEBENCH_OFFLINE is set, meaning no network pulls."""
    v = os.getenv("SWEBENCH_OFFLINE", "0").strip().lower()
    return v not in {"0", "false", "no", "off", ""}



def _docker_image_exists_locally(image: str) -> bool:
    r = subprocess.run(
        [DOCKER_EXECUTABLE, "image", "inspect", image],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return r.returncode == 0


def _docker_pull_with_retries(image: str, *, timeout_per_attempt: int) -> None:
    """Pull *image* with retries (helps transient registry EOF / reset)."""
    raw = os.getenv("SWEBENCH_DOCKER_PULL_RETRIES", "5").strip()
    try:
        max_attempts = max(1, int(raw))
    except ValueError:
        max_attempts = 5

    last_tail = ""
    for attempt in range(1, max_attempts + 1):
        logger.info("docker pull %s (attempt %s/%s)", image, attempt, max_attempts)
        try:
            result = subprocess.run(
                [DOCKER_EXECUTABLE, "pull", image],
                capture_output=True,
                text=True,
                timeout=timeout_per_attempt,
                check=False,
            )
        except subprocess.TimeoutExpired:
            last_tail = f"timed out after {timeout_per_attempt}s"
            if attempt >= max_attempts:
                break
        else:
            if result.returncode == 0:
                return
            combined = (result.stderr or "") + "\n" + (result.stdout or "")
            last_tail = combined.strip()[-2000:] or "(no docker output)"

        if attempt < max_attempts:
            delay = min(120, 5 * attempt)
            logger.warning(
                "docker pull failed; retrying in %ss (%s/%s)",
                delay,
                attempt,
                max_attempts,
            )
            time.sleep(delay)

    hint = (
        "Registry errors (EOF, connection reset) usually mean Docker Hub is unreachable from your "
        "network — try VPN, HTTP(S)_PROXY, or a registry mirror in Docker Engine settings."
    )
    raise RuntimeError(
        f"docker pull failed after {max_attempts} attempts for {image!r}.\n"
        f"Last output: {last_tail}\n{hint}"
    )


def get_swebench_docker_image_name(instance: dict) -> str:
    """Derive the Docker image name for a SWE-Bench instance.

    Priority: ``image_name`` > ``docker_image`` > convention-based name.
    """
    image_name = instance.get("image_name") or instance.get("docker_image")
    if image_name is None:
        iid = instance["instance_id"]
        id_docker_compatible = iid.replace("__", "_1776_")
        image_name = f"docker.io/swebench/sweb.eval.x86_64.{id_docker_compatible}:latest".lower()
    return image_name


@dataclass
class DockerSession:
    """Manages a single Docker container for one SWE-Bench instance.

    Lifecycle: ``start()`` -> ``exec_command()`` (many) -> ``cleanup()``.
    """

    image: str
    cwd: str = "/testbed"
    timeout: int = 60
    container_timeout: str = "2h"
    pull_timeout: int = field(
        default_factory=lambda: int(os.getenv("SWEBENCH_PULL_TIMEOUT", "3600"))
    )
    env_vars: dict[str, str] = field(default_factory=lambda: {
        "PAGER": "cat",
        "MANPAGER": "cat",
        "LESS": "-R",
        "PIP_PROGRESS_BAR": "off",
        "TQDM_DISABLE": "1",
    })
    interpreter: list[str] = field(default_factory=lambda: ["bash", "-c"])
    container_id: str | None = field(default=None, init=False, repr=False)

    def start(self) -> str:
        """Start a detached container. Returns the container id."""
        if not _docker_image_exists_locally(self.image):
            if _is_offline():
                raise RuntimeError(
                    f"Image {self.image!r} not found locally and SWEBENCH_OFFLINE=1. "
                    "Run environment/tasks/swebench/scripts/pull_swebench_images.py first, or unset SWEBENCH_OFFLINE."
                )
            _docker_pull_with_retries(self.image, timeout_per_attempt=self.pull_timeout)

        # Container name prefix can be overridden via SWEBENCH_CONTAINER_PREFIX.
        # Baseline launchers set this to a per-launcher unique value so their
        # cleanup only targets their own containers and never clobbers a
        # sibling launcher running concurrently. Default keeps the legacy
        # ``agent-evolve-swebench-`` prefix so main.py and existing scripts
        # are unaffected.
        prefix = os.getenv("SWEBENCH_CONTAINER_PREFIX", "agent-evolve-swebench").strip()
        if not prefix:
            prefix = "agent-evolve-swebench"
        name = f"{prefix}-{uuid.uuid4().hex[:8]}"
        cmd = [
            DOCKER_EXECUTABLE, "run", "-d",
            "--name", name,
            "-w", self.cwd,
            "--rm",
            self.image,
            "sleep", self.container_timeout,
        ]
        logger.info("Starting container: %s", shlex.join(cmd))
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.pull_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"docker run timed out after {self.pull_timeout}s (image pull may need longer; "
                f"set SWEBENCH_PULL_TIMEOUT). Command: {shlex.join(cmd)}"
            ) from exc
        if result.returncode != 0:
            err = (result.stderr or result.stdout or "").strip()
            tail = err[-4000:] if err else "(no docker output)"
            raise RuntimeError(
                f"docker run failed (exit {result.returncode}): {tail}\nCommand: {shlex.join(cmd)}"
            )
        self.container_id = result.stdout.strip()
        logger.info("Container started: %s (%s)", name, self.container_id[:12])
        return self.container_id

    def exec_command(self, command: str, *, timeout: int | None = None) -> dict[str, Any]:
        """Execute *command* inside the running container."""
        if not self.container_id:
            raise RuntimeError("Container not started. Call start() first.")

        cmd = [DOCKER_EXECUTABLE, "exec", "-w", self.cwd]
        for key, value in self.env_vars.items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.extend([self.container_id, *self.interpreter, command])

        try:
            result = subprocess.run(
                cmd, text=True,
                timeout=timeout or self.timeout,
                encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            return {
                "output": result.stdout,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired as exc:
            raw = getattr(exc, "output", None)
            raw = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
            return {
                "output": raw,
                "returncode": -1,
                "error": f"Timeout ({timeout or self.timeout}s)",
            }
        except Exception as exc:
            return {
                "output": "",
                "returncode": -1,
                "error": str(exc),
            }

    def cleanup(self) -> None:
        """Stop and remove the container (synchronous, best-effort)."""
        if self.container_id is None:
            return
        cid = self.container_id
        self.container_id = None
        subprocess.run(
            [DOCKER_EXECUTABLE, "stop", "-t", "30", cid],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        subprocess.run(
            [DOCKER_EXECUTABLE, "rm", "-f", cid],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        logger.info("Container stopped and removed: %s", cid[:12])
