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
    pull_timeout: int = 300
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
        name = f"agent-evolve-swebench-{uuid.uuid4().hex[:8]}"
        cmd = [
            DOCKER_EXECUTABLE, "run", "-d",
            "--name", name,
            "-w", self.cwd,
            "--rm",
            self.image,
            "sleep", self.container_timeout,
        ]
        logger.info("Starting container: %s", shlex.join(cmd))
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=self.pull_timeout, check=True,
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
        """Stop and remove the container (async, best-effort)."""
        if self.container_id is None:
            return
        cid = self.container_id
        self.container_id = None
        cmd = f"(timeout 60 {DOCKER_EXECUTABLE} stop {cid} || {DOCKER_EXECUTABLE} rm -f {cid}) >/dev/null 2>&1 &"
        subprocess.Popen(cmd, shell=True)
        logger.info("Container cleanup initiated: %s", cid[:12])
