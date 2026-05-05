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

import yaml

logger = logging.getLogger(__name__)

DOCKER_EXECUTABLE = os.getenv("TB_DOCKER_EXECUTABLE", "docker")

# Fixed in-container paths — the TB-1 docker-compose.yaml files reference these
# via ${T_BENCH_*} env vars.
CONTAINER_LOGS_PATH = "/logs"
CONTAINER_AGENT_LOGS_PATH = "/agent-logs"
CONTAINER_TEST_DIR = "/tests"
CLIENT_SERVICE_NAME = "client"
CLIENT_CWD = "/app"

# Cache mount config (used when TB1_CACHE_HOST_DIR is set). Same set as TB-2
# for parity. Keep as module-level constants — defining as `tuple` annotated
# class attrs on the dataclass would cause @dataclass to misread them as fields.
_CACHE_SUBS: tuple[str, ...] = (
    "hf", "pip", "apt", "apt_lists", "torch",
    "uv", "cargo_reg", "cargo_git", "go_mod", "go_build",
    "npm", "gem",
)
_CACHE_VOLUMES: tuple[tuple[str, str], ...] = (
    ("hf", "/root/.cache/huggingface"),
    ("pip", "/root/.cache/pip"),
    ("apt", "/var/cache/apt/archives"),
    ("apt_lists", "/var/lib/apt/lists"),
    ("torch", "/root/.cache/torch"),
    ("uv", "/root/.cache/uv"),
    ("cargo_reg", "/root/.cargo/registry"),
    ("cargo_git", "/root/.cargo/git"),
    ("go_mod", "/root/go/pkg/mod"),
    ("go_build", "/root/.cache/go-build"),
    ("npm", "/root/.npm"),
    ("gem", "/root/.gem"),
)
# Use list-of-"K=V" form to match TB-1 base compose schema. Mixing list+dict
# in the merge would either error or replace the whole list (compose behavior
# is documented as "same type only" for environment), so we mirror the base.
_CACHE_ENV: tuple[str, ...] = (
    "HF_HOME=/root/.cache/huggingface",
    "HF_HUB_CACHE=/root/.cache/huggingface/hub",
    "TRANSFORMERS_CACHE=/root/.cache/huggingface",
    "PIP_CACHE_DIR=/root/.cache/pip",
    "TORCH_HOME=/root/.cache/torch",
    "UV_CACHE_DIR=/root/.cache/uv",
    "CARGO_HOME=/root/.cargo",
    "GOPATH=/root/go",
    "GOMODCACHE=/root/go/pkg/mod",
    "GOCACHE=/root/.cache/go-build",
    "npm_config_cache=/root/.npm",
    "GEM_HOME=/root/.gem",
)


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
    cache_override_path: Path | None = field(default=None, init=False, repr=False)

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

        # Optional cache mount via TB1_CACHE_HOST_DIR — writes a per-episode
        # compose override yaml that injects bind-mount volumes + env vars
        # for HF / pip / apt / etc. into the client service at RUNTIME (not
        # build-time; Dockerfile RUN apt/pip steps are baked in image build
        # and don't see these mounts). No-op when env unset. Must run before
        # the compose up call below so the override participates in the
        # compose CLI invocation.
        self.cache_override_path = self._maybe_write_cache_override()

        compose_file = self.task_dir / "docker-compose.yaml"
        if not compose_file.exists():
            raise FileNotFoundError(f"docker-compose.yaml missing at {compose_file}")

        # When TB1_USE_ACR=1 is set the operator has pre-pulled the client
        # image to a stable local tag (matching ${T_BENCH_TASK_DOCKER_CLIENT_IMAGE_NAME})
        # so compose can skip the Dockerfile build entirely. Falls back to
        # --build if the image is somehow missing locally.
        skip_build = os.getenv("TB1_USE_ACR", "0").strip() == "1"
        up_args = ["up", "-d"] if skip_build else ["up", "-d", "--build"]

        # Any failure from this point on — build error, partial service-up,
        # missing container, docker cp error — must tear down whatever state
        # compose already registered. Otherwise re-runs accumulate zombies.
        try:
            up_cmd = self._compose_cmd(up_args)
            logger.info("[%s] compose up: %s", self.task_id, shlex.join(up_cmd))
            result = self._run(up_cmd, timeout=self.build_timeout)
            if result.returncode != 0:
                raise RuntimeError(
                    f"docker compose up failed (rc={result.returncode}): "
                    f"{(result.stderr or result.stdout or '').strip()[-2000:]}"
                )

            self.container_id = self._resolve_client_cid()
            self._copy_tests_into_container()
        except Exception as start_exc:
            logger.warning(
                "[%s] start() failed: prefix=%r container=%r exc_type=%s msg=%s; rolling back",
                self.task_id, self.prefix, self.container_id, type(start_exc).__name__, str(start_exc)[:400],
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
        cmd = [
            DOCKER_EXECUTABLE, "compose",
            "-p", prefix,
            "-f", str(compose_file.absolute()),
        ]
        # Stack override yaml (if any) AFTER the base compose file. Compose
        # merges multiple -f files: list keys (volumes, ports) are appended,
        # mapping keys (environment) are merged with later wins.
        if self.cache_override_path is not None:
            cmd += ["-f", str(self.cache_override_path.absolute())]
        cmd += args
        return cmd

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

    # ------------------------------------------------------------------
    # Optional cache mount (TB1_CACHE_HOST_DIR)
    # ------------------------------------------------------------------

    def _maybe_write_cache_override(self) -> Path | None:
        """Write a docker-compose override yaml that adds cache bind-mounts
        + env vars to the client service.

        Returns the path of the written override file, or ``None`` when
        ``TB1_CACHE_HOST_DIR`` is unset.

        Affects RUNTIME only — Dockerfile ``RUN apt-get/pip`` steps during
        ``compose up --build`` are baked at image-build time and do not see
        these bind mounts. Only task-script-internal apt/pip/curl/etc inside
        the running container benefit.

        Skips any cache target whose container path is already mounted by
        the base compose file (some tasks pre-populate /root/.cache/* for
        their own fixtures; we must not shadow those).

        chmod 0o777 is best-effort: pip checks ``os.access(write)`` against
        the host-side owner and silently disables caching if it can't write
        as the host UID, while HF / apt fall through via the container's
        CAP_DAC_OVERRIDE. The host user always retains chmod rights on the
        parent subdir it created via ``os.makedirs`` (only file contents
        inside get chowned to root by the container, not the dir itself).
        """
        cache_root_raw = os.getenv("TB1_CACHE_HOST_DIR", "").strip()
        if not cache_root_raw:
            return None

        # Normalize: expand ~ then resolve to absolute. Compose -v requires
        # an absolute host path; relative paths bind from the wrong cwd.
        cache_root = str(Path(cache_root_raw).expanduser().resolve())
        if not os.path.isabs(cache_root):
            raise RuntimeError(
                f"TB1_CACHE_HOST_DIR={cache_root_raw}: must resolve to an "
                f"absolute path (got {cache_root})."
            )

        for sub in _CACHE_SUBS:
            sub_path = os.path.join(cache_root, sub)
            try:
                os.makedirs(sub_path, exist_ok=True)
            except OSError as exc:
                raise RuntimeError(
                    f"TB1_CACHE_HOST_DIR={cache_root}: cannot create '{sub}/' "
                    f"({exc}). Fix permissions on host or unset the env to "
                    f"disable cache mounts."
                ) from exc
            try:
                os.chmod(sub_path, 0o777)
            except OSError:
                # Already root-owned from a prior run with a different host
                # UID; container root can still write via dir ownership.
                pass

        # Skip any cache target whose container path is already mounted in
        # the base compose. compose merges volumes by APPEND (not by-target
        # replace), so duplicate targets become "last bind wins" at docker-run
        # time — we'd silently shadow a task's task-specific mount. Only
        # writing safe (non-overlapping) ones avoids that risk.
        base_targets = self._client_volume_targets()
        skipped = [
            (sub, container_path)
            for sub, container_path in _CACHE_VOLUMES
            if container_path in base_targets
        ]
        kept = [
            (sub, container_path)
            for sub, container_path in _CACHE_VOLUMES
            if container_path not in base_targets
        ]
        if skipped:
            logger.warning(
                "[%s] cache mount: skipping %d target(s) already mounted by "
                "base compose: %s",
                self.task_id, len(skipped),
                [container_path for _, container_path in skipped],
            )
        if not kept:
            # Nothing to add; treat as no-op (caller's _compose_cmd path will
            # see cache_override_path is None and behave as if disabled).
            return None

        override = {
            "services": {
                CLIENT_SERVICE_NAME: {
                    "volumes": [
                        f"{cache_root}/{sub}:{container_path}"
                        for sub, container_path in kept
                    ],
                    "environment": list(_CACHE_ENV),
                }
            }
        }

        override_path = (
            self.host_artifacts_dir / self.task_id / self.prefix
            / "compose.cache.override.yaml"
        )
        override_path.parent.mkdir(parents=True, exist_ok=True)
        with open(override_path, "w") as f:
            yaml.safe_dump(override, f, sort_keys=False)
        return override_path

    def _client_volume_targets(self) -> set[str]:
        """Parse base docker-compose.yaml; return container-side volume
        targets defined on the client service. Empty set on parse error or
        when no client service / volumes are present.

        Volume entries can be short-form (``"src:tgt"`` or ``"src:tgt:opts"``)
        or long-form (``{type, source, target, ...}``). We extract target only.
        """
        compose_file = self.task_dir / "docker-compose.yaml"
        if not compose_file.exists():
            return set()
        try:
            with open(compose_file) as f:
                data = yaml.safe_load(f) or {}
        except (yaml.YAMLError, OSError) as exc:
            logger.debug("could not parse base compose for volume scan: %s", exc)
            return set()

        client = (data.get("services") or {}).get(CLIENT_SERVICE_NAME) or {}
        vols = client.get("volumes") or []
        targets: set[str] = set()
        for v in vols:
            if isinstance(v, str):
                # short form "src:tgt[:opts]"; tgt is segment 1 (after split)
                parts = v.split(":")
                if len(parts) >= 2:
                    targets.add(parts[1])
            elif isinstance(v, dict):
                tgt = v.get("target")
                if isinstance(tgt, str):
                    targets.add(tgt)
        return targets
