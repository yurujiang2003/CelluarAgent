"""Docker-Compose helpers for the terminal-bench task environment.

Each episode spins up a fresh per-task `docker compose` stack, copies the
task's ``run-tests.sh`` + ``tests/`` directory into the client container at
``/tests/``, executes agent commands via ``docker compose exec``, and tears
the stack down on ``cleanup()``.

Reference (TB-1 source, cloned to ``ref_codes/terminal-bench/``):
  terminal_bench/terminal/docker_compose_manager.py:14-22  — env-var names
  terminal_bench/terminal/docker_compose_manager.py:182-218 — tar-put pattern
  terminal_bench/harness.py:544-555                        — copy-after-up ordering
"""
from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DOCKER_EXECUTABLE = os.getenv("TB_DOCKER_EXECUTABLE", "docker")

# Fixed in-container paths — the TB-1 docker-compose.yaml files reference these
# via ${T_BENCH_*} env vars.
CONTAINER_LOGS_PATH = "/logs"
CONTAINER_AGENT_LOGS_PATH = "/agent-logs"
CONTAINER_TEST_DIR = "/tests"
CLIENT_SERVICE_NAME = "client"
CLIENT_CWD = "/app"


def build_t_bench_env_vars(
    *,
    task_id: str,
    prefix: str,
    host_logs_dir: Path,
) -> dict[str, str]:
    """Return the 8 ``T_BENCH_*`` env vars required by TB-1 compose files.

    The 4 per-task vars (prefix, image, container, task-logs) vary per episode;
    the 4 fixed constants match upstream's ``DockerComposeManager`` class vars.
    """
    host_logs_dir.mkdir(parents=True, exist_ok=True)
    return {
        "T_BENCH_TASK_DOCKER_NAME_PREFIX": prefix,
        "T_BENCH_TASK_DOCKER_CLIENT_IMAGE_NAME": f"{prefix}-client:local",
        "T_BENCH_TASK_DOCKER_CLIENT_CONTAINER_NAME": f"{prefix}-client",
        "T_BENCH_TASK_LOGS_PATH": str(host_logs_dir.absolute()),
        "T_BENCH_TASK_AGENT_LOGS_PATH": "",
        "T_BENCH_CONTAINER_LOGS_PATH": CONTAINER_LOGS_PATH,
        "T_BENCH_CONTAINER_AGENT_LOGS_PATH": CONTAINER_AGENT_LOGS_PATH,
        "T_BENCH_TEST_DIR": CONTAINER_TEST_DIR,
    }


@dataclass
class ComposeSession:
    """Manages one ``docker compose`` stack per episode.

    Lifecycle: ``start()`` → ``exec_command()`` (many) → ``run_tests()`` → ``cleanup()``.
    """

    task_id: str
    task_dir: Path
    host_artifacts_dir: Path                   # {module_dir}/artifacts
    episode: int = 0
    timeout: int = 60                          # per-exec default
    build_timeout: int = 600                   # compose up --build ceiling
    test_timeout: int = 180                    # run-tests.sh ceiling
    prefix: str = field(default="", init=False, repr=False)
    env: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    container_id: str | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> str:
        """Build + start the compose stack; copy tests/ into the container.

        Returns the client container id.
        """
        # Docker Compose project names allow only [a-z0-9_-]; 8 v0.1.1 tasks have
        # dotted IDs (.easy/.hard) which would fail `compose -p`. Collapse any
        # non-conforming char to '-', lowercase for safety.
        safe_id = re.sub(r"[^a-z0-9_-]", "-", self.task_id.lower()).strip("-") or "task"
        suffix = uuid.uuid4().hex[:8]
        # Optional TB_PREFIX_TAG lets a wrapper (e.g. GEPA) carve its containers
        # into a uniquely-named namespace so cleanup matchers can target only
        # its own containers, not concurrent Phase-A / other-wrapper sessions.
        tag = re.sub(r"[^a-z0-9_-]", "-", os.getenv("TB_PREFIX_TAG", "").lower()).strip("-")
        if tag:
            self.prefix = f"agent-evolve-tb-{tag}-{safe_id}-{suffix}"
        else:
            self.prefix = f"agent-evolve-tb-{safe_id}-{suffix}"
        # Keyed by prefix (which carries the per-episode UUID) so concurrent
        # runs on the same task can't clobber each other's on-disk artifacts.
        host_logs = self.host_artifacts_dir / self.task_id / self.prefix / "logs"
        self.env = build_t_bench_env_vars(
            task_id=self.task_id,
            prefix=self.prefix,
            host_logs_dir=host_logs,
        )

        compose_file = self.task_dir / "docker-compose.yaml"
        if not compose_file.exists():
            raise FileNotFoundError(f"docker-compose.yaml missing at {compose_file}")

        # Any failure from this point on — build error, partial service-up,
        # missing container, docker cp error — must tear down whatever state
        # compose already registered. Otherwise re-runs accumulate zombies.
        try:
            up_cmd = self._compose_cmd(["up", "-d", "--build"])
            logger.info("[%s] compose up: %s", self.task_id, shlex.join(up_cmd))
            result = self._run(up_cmd, timeout=self.build_timeout)
            if result.returncode != 0:
                raise RuntimeError(
                    f"docker compose up failed (rc={result.returncode}): "
                    f"{(result.stderr or result.stdout or '').strip()[-2000:]}"
                )

            self.container_id = self._resolve_client_cid()
            self._copy_tests_into_container()
        except Exception:
            logger.warning(
                "[%s] start() failed after project=%s was registered; rolling back",
                self.task_id, self.prefix,
            )
            try:
                self.cleanup()
            except Exception as rollback_exc:
                logger.debug("rollback cleanup also failed: %s", rollback_exc)
            raise

        logger.info("[%s] container=%s prefix=%s", self.task_id, self.container_id[:12], self.prefix)
        return self.container_id

    def exec_command(self, command: str, *, timeout: int | None = None) -> dict[str, Any]:
        """Run *command* in the client container via ``docker compose exec``."""
        if not self.container_id:
            raise RuntimeError("ComposeSession not started. Call start() first.")
        cmd = self._compose_cmd([
            "exec", "-T",
            "-w", CLIENT_CWD,
            CLIENT_SERVICE_NAME,
            "bash", "-c", command,
        ])
        try:
            result = subprocess.run(
                cmd,
                env={**os.environ, **self.env},
                text=True,
                timeout=timeout or self.timeout,
                encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            return {"output": result.stdout or "", "returncode": result.returncode}
        except subprocess.TimeoutExpired as exc:
            raw = getattr(exc, "output", None)
            raw = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
            return {
                "output": raw,
                "returncode": -1,
                "error": f"Timeout ({timeout or self.timeout}s)",
            }

    def run_tests(self) -> dict[str, Any]:
        """Run ``bash /tests/run-tests.sh`` in the client container."""
        return self.exec_command(
            f"bash {CONTAINER_TEST_DIR}/run-tests.sh",
            timeout=self.test_timeout,
        )

    def cleanup(self) -> None:
        """Tear down the compose stack; best-effort."""
        if not self.prefix:
            return
        prefix = self.prefix
        self.prefix = ""
        self.container_id = None
        down_cmd = self._compose_cmd(
            ["down", "-v", "--remove-orphans", "--timeout", "30"],
            prefix_override=prefix,
        )
        try:
            result = subprocess.run(
                down_cmd,
                env={**os.environ, **self.env},
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if result.returncode != 0:
                logger.debug(
                    "compose down rc=%s: %s",
                    result.returncode,
                    (result.stderr or result.stdout or "").strip()[-500:],
                )
        except Exception as exc:
            logger.debug("compose down raised: %s", exc)

    def __del__(self) -> None:
        try:
            self.cleanup()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _compose_cmd(self, args: list[str], *, prefix_override: str | None = None) -> list[str]:
        prefix = prefix_override or self.prefix
        compose_file = self.task_dir / "docker-compose.yaml"
        return [
            DOCKER_EXECUTABLE, "compose",
            "-p", prefix,
            "-f", str(compose_file.absolute()),
            *args,
        ]

    def _run(self, cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess:
        return subprocess.run(
            cmd,
            env={**os.environ, **self.env},
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def _resolve_client_cid(self) -> str:
        cmd = self._compose_cmd(["ps", "-q", CLIENT_SERVICE_NAME])
        result = self._run(cmd, timeout=30)
        cid = (result.stdout or "").strip().splitlines()
        if result.returncode != 0 or not cid:
            raise RuntimeError(
                f"Could not resolve client container id "
                f"(rc={result.returncode}, out={result.stdout!r}, err={result.stderr!r})"
            )
        return cid[0]

    def _copy_tests_into_container(self) -> None:
        """Copy ``run-tests.sh`` + ``tests/`` into ``/tests/`` via ``docker cp``.

        Upstream builds a tar in memory and uses the docker Python SDK; we avoid
        that dependency by shelling out to ``docker cp`` (TB-1 itself falls back
        to this pattern on CLI-only setups).
        """
        if not self.container_id:
            raise RuntimeError("container_id unset; _resolve_client_cid() not called")

        run_tests_sh = self.task_dir / "run-tests.sh"
        tests_dir = self.task_dir / "tests"
        if not run_tests_sh.exists():
            raise FileNotFoundError(f"run-tests.sh missing at {run_tests_sh}")
        if not tests_dir.is_dir():
            raise FileNotFoundError(f"tests/ dir missing at {tests_dir}")

        mk = subprocess.run(
            [DOCKER_EXECUTABLE, "exec", self.container_id, "mkdir", "-p", CONTAINER_TEST_DIR],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if mk.returncode != 0:
            raise RuntimeError(
                f"mkdir {CONTAINER_TEST_DIR} failed: {(mk.stderr or mk.stdout or '').strip()}"
            )

        self._docker_cp(str(run_tests_sh), f"{self.container_id}:{CONTAINER_TEST_DIR}/run-tests.sh")
        # Trailing "/." copies the DIRECTORY CONTENTS into /tests/ rather than the
        # dir itself; pathlib.Path would strip "/." during normalization, so pass
        # a plain string here.
        self._docker_cp(f"{tests_dir}/.", f"{self.container_id}:{CONTAINER_TEST_DIR}/")

    @staticmethod
    def _docker_cp(src: str, dst: str) -> None:
        cmd = [DOCKER_EXECUTABLE, "cp", src, dst]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"docker cp {src} → {dst} failed (rc={result.returncode}): "
                f"{(result.stderr or result.stdout or '').strip()[-500:]}"
            )
