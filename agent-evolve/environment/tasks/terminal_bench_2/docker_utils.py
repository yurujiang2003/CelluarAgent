"""Raw `docker run`-based session helpers for the terminal-bench-2 task env.

Each episode pulls (if needed) the prebuilt task image, starts a single
client container with `docker run -d ... sleep infinity`, copies the task's
``tests/`` dir into ``/tests/`` via ``docker cp``, and executes agent commands
via ``docker exec``. ``run_tests()`` runs ``bash /tests/test.sh`` and reads
``/logs/verifier/reward.txt`` to derive the reward.

Why not docker-compose: TB-2 tasks ship Dockerfile only — 0/89 ship a
docker-compose.yaml. The harness driving the container is our responsibility.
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

DOCKER_EXECUTABLE = os.getenv("TB2_DOCKER_EXECUTABLE", "docker")

CONTAINER_LOGS_PATH = "/logs"
CONTAINER_VERIFIER_DIR = "/logs/verifier"
CONTAINER_REWARD_FILE = "/logs/verifier/reward.txt"
CONTAINER_TEST_DIR = "/tests"
CLIENT_CWD = "/app"

# Docker container names: [a-zA-Z0-9][a-zA-Z0-9_.-]+ — but we collapse dots
# to hyphens for portability with our session-key paths and to match the
# TB-1 sanitizer behaviour.
_NAME_SANITIZER = re.compile(r"[^a-z0-9_-]")


def _sanitize_id(task_id: str) -> str:
    safe = _NAME_SANITIZER.sub("-", task_id.lower()).strip("-")
    return safe or "task"


@dataclass
class DockerSession:
    """Manages one ``docker run`` container per episode.

    Lifecycle: ``start()`` → ``exec_command()`` (many) → ``run_tests()`` → ``cleanup()``.
    """

    task_id: str
    task_dir: Path
    docker_image: str
    host_artifacts_dir: Path                   # {module_dir}/artifacts
    episode: int = 0
    cpus: int | float = 1
    memory: str = "2G"
    storage: str = "10G"                       # logged-only; not enforced
    timeout: int = 60                          # per-exec default
    pull_timeout: int = 900                    # docker pull ceiling
    test_timeout: int = 900                    # test.sh ceiling
    prefix: str = field(default="", init=False, repr=False)
    container_name: str = field(default="", init=False, repr=False)
    container_id: str | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> str:
        """Pull (if missing) + run the container; copy tests/ into ``/tests/``.

        Returns the container id.
        """
        safe_id = _sanitize_id(self.task_id)
        suffix = uuid.uuid4().hex[:8]
        # Optional TB_PREFIX_TAG lets a wrapper (e.g. GEPA Phase 2) carve its
        # containers into a uniquely-named namespace; cleanup matchers can then
        # target only its own containers, not concurrent Phase-A sessions.
        tag = re.sub(r"[^a-z0-9_-]", "-", os.getenv("TB_PREFIX_TAG", "").lower()).strip("-")
        if tag:
            self.prefix = f"agent-evolve-tb2-{tag}-{safe_id}-{suffix}"
        else:
            self.prefix = f"agent-evolve-tb2-{safe_id}-{suffix}"
        self.container_name = f"{self.prefix}-client"

        if self.storage and self.storage != "10G":
            # Storage caps need rootless / overlay2 size= mount opts; refuse
            # to silently ignore the manifest field but don't block runs.
            logger.warning(
                "[%s] storage=%s requested but storage caps not enforced "
                "in default Docker setup; ignoring",
                self.task_id, self.storage,
            )

        self._ensure_image()

        # Any failure from this point on (run, cp, mkdir) MUST tear down the
        # already-created container. Otherwise re-runs accumulate zombies.
        run_started = False
        try:
            self.container_id = self._docker_run()
            run_started = True
            self._prepare_dirs()
            self._copy_tests_into_container()
        except Exception:
            logger.warning(
                "[%s] start() failed after container=%s was created; rolling back",
                self.task_id, self.container_name,
            )
            if run_started:
                try:
                    self.cleanup()
                except Exception as rollback_exc:
                    logger.debug("rollback cleanup also failed: %s", rollback_exc)
            raise

        logger.info(
            "[%s] container=%s name=%s prefix=%s",
            self.task_id, (self.container_id or "")[:12], self.container_name, self.prefix,
        )
        return self.container_id or ""

    def exec_command(self, command: str, *, timeout: int | None = None) -> dict[str, Any]:
        """Run *command* in the client container via ``docker exec``.

        ``command`` is passed as a single argv element to ``bash -c`` — Docker's
        argv handling guarantees no host-shell interpolation; the only injection
        surface is whatever the command itself does inside the container, which
        is the agent's own privilege.
        """
        if not self.container_id:
            raise RuntimeError("DockerSession not started. Call start() first.")
        cmd = [
            DOCKER_EXECUTABLE, "exec",
            "-w", CLIENT_CWD,
            self.container_id,
            "bash", "-c", command,
        ]
        try:
            result = subprocess.run(
                cmd,
                text=True,
                timeout=timeout or self.timeout,
                encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                check=False,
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
        """Run ``bash /tests/test.sh`` then read ``/logs/verifier/reward.txt``.

        Returns a dict with ``output``, ``returncode``, ``reward`` (float in
        {0.0, 1.0}), and ``reward_raw`` (the literal file contents). On any
        unexpected reward content (file missing, garbled), ``reward=0.0`` and
        the dict carries an ``error`` field so the caller can surface it.
        """
        run = self.exec_command(
            f"bash {CONTAINER_TEST_DIR}/test.sh",
            timeout=self.test_timeout,
        )
        output = run.get("output", "") or ""
        returncode = int(run.get("returncode", -1))
        payload: dict[str, Any] = {
            "output": output,
            "returncode": returncode,
            "reward": 0.0,
            "reward_raw": "",
        }
        if "error" in run:
            payload["error"] = run["error"]

        # cat reward.txt in a separate exec — even when test.sh hits a non-zero
        # exit, the script writes either '0' or '1' before returning. Any
        # infra-level failure (timeout, docker daemon error, container died)
        # is captured and surfaced as reward=0 + error field.
        try:
            cat = subprocess.run(
                [
                    DOCKER_EXECUTABLE, "exec",
                    self.container_id,
                    "cat", CONTAINER_REWARD_FILE,
                ],
                capture_output=True, text=True, timeout=30, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            payload.setdefault("error", f"reward.txt cat timeout: {exc}")
            return payload
        except Exception as exc:
            payload.setdefault("error", f"reward.txt cat raised: {exc}")
            return payload

        raw = (cat.stdout or "").strip()
        payload["reward_raw"] = raw
        if cat.returncode != 0 or raw not in ("0", "1"):
            payload.setdefault(
                "error",
                f"reward.txt unreadable or invalid (rc={cat.returncode}, raw={raw!r})",
            )
            return payload

        payload["reward"] = 1.0 if raw == "1" else 0.0
        return payload

    def cleanup(self) -> None:
        """Remove the container; best-effort."""
        if not self.container_name:
            return
        name = self.container_name
        self.container_name = ""
        self.container_id = None
        cmd = [DOCKER_EXECUTABLE, "rm", "-f", name]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, check=False,
            )
            if result.returncode != 0:
                logger.debug(
                    "docker rm rc=%s: %s",
                    result.returncode,
                    (result.stderr or result.stdout or "").strip()[-500:],
                )
        except Exception as exc:
            logger.debug("docker rm raised: %s", exc)

    def __del__(self) -> None:
        try:
            self.cleanup()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _ensure_image(self) -> None:
        """If the image isn't local, ``docker pull`` it."""
        inspect = subprocess.run(
            [DOCKER_EXECUTABLE, "image", "inspect", self.docker_image],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if inspect.returncode == 0:
            return
        logger.info("[%s] pulling image %s", self.task_id, self.docker_image)
        pull_cmd = [DOCKER_EXECUTABLE, "pull", self.docker_image]
        result = subprocess.run(
            pull_cmd, capture_output=True, text=True,
            timeout=self.pull_timeout, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"docker pull {self.docker_image} failed (rc={result.returncode}): "
                f"{(result.stderr or result.stdout or '').strip()[-2000:]}"
            )

    def _docker_run(self) -> str:
        # Optional proxy env injection. Set TB2_CONTAINER_PROXY to a proxy URL
        # (e.g. ``http://172.17.0.1:7891``) when the host's outbound network
        # only works through a proxy that isn't reachable from inside the
        # container by default. Tasks that need huggingface / pypi / apt
        # mirrors then pick up HTTPS_PROXY/HTTP_PROXY at exec time.
        cmd = [
            DOCKER_EXECUTABLE, "run", "-d",
            "--name", self.container_name,
            f"--cpus={self.cpus}",
            f"--memory={self.memory}",
        ]

        # Optional cache volumes — host-side dir bind-mounted into container
        # cache locations. Lets repeated runs across ckpts share downloaded
        # HF models, pip wheels, apt deb files. Set TB2_CACHE_HOST_DIR to a
        # writable host path (e.g. ``/home/star/tb2_cache``); subdirs are
        # auto-created. No-op when env unset (default). Hard-fails on mkdir
        # error: if the env is set, the operator is asking for cache; silently
        # falling back to no-cache would burn the bandwidth budget unseen.
        cache_root = os.getenv("TB2_CACHE_HOST_DIR", "").strip()
        if cache_root:
            # chmod 0o777 so the container's root user (UID 0) can write into
            # subdirs owned by the host's regular user. Without it, pip checks
            # `os.access(write)` against the host owner and *silently disables
            # caching* (with a "directory not owned by current user" warning),
            # while HF and apt fall through via Linux's CAP_DAC_OVERRIDE. The
            # chmod is best-effort: once container root chowns the subdir
            # contents to root:root the host user can no longer chmod the
            # dir, but the container can still write to it (it owns it).
            #
            # Subdirs covered (host -> container):
            #   hf          -> /root/.cache/huggingface
            #   pip         -> /root/.cache/pip
            #   apt         -> /var/cache/apt/archives        (.deb files)
            #   apt_lists   -> /var/lib/apt/lists             (sources lists, ~100MB/task)
            #   torch       -> /root/.cache/torch
            #   uv          -> /root/.cache/uv                (uv pip install)
            #   cargo_reg   -> /root/.cargo/registry          (Rust crates)
            #   cargo_git   -> /root/.cargo/git               (Rust git deps)
            #   go_mod      -> /root/go/pkg/mod               (Go modules)
            #   go_build    -> /root/.cache/go-build          (Go build cache)
            #   npm         -> /root/.npm                     (Node packages)
            #   gem         -> /root/.gem                     (Ruby gems)
            cache_subs = (
                "hf", "pip", "apt", "apt_lists", "torch",
                "uv", "cargo_reg", "cargo_git", "go_mod", "go_build",
                "npm", "gem",
            )
            for sub in cache_subs:
                sub_path = os.path.join(cache_root, sub)
                try:
                    os.makedirs(sub_path, exist_ok=True)
                except OSError as exc:
                    raise RuntimeError(
                        f"TB2_CACHE_HOST_DIR={cache_root}: cannot create '{sub}/' "
                        f"({exc}). Fix permissions on host or unset the env to "
                        f"disable cache mounts."
                    ) from exc
                try:
                    os.chmod(sub_path, 0o777)
                except OSError:
                    # Already root-owned from a prior run; container root
                    # can still write via dir ownership.
                    pass
            cmd += [
                "-v", f"{cache_root}/hf:/root/.cache/huggingface",
                "-v", f"{cache_root}/pip:/root/.cache/pip",
                "-v", f"{cache_root}/apt:/var/cache/apt/archives",
                "-v", f"{cache_root}/apt_lists:/var/lib/apt/lists",
                "-v", f"{cache_root}/torch:/root/.cache/torch",
                "-v", f"{cache_root}/uv:/root/.cache/uv",
                "-v", f"{cache_root}/cargo_reg:/root/.cargo/registry",
                "-v", f"{cache_root}/cargo_git:/root/.cargo/git",
                "-v", f"{cache_root}/go_mod:/root/go/pkg/mod",
                "-v", f"{cache_root}/go_build:/root/.cache/go-build",
                "-v", f"{cache_root}/npm:/root/.npm",
                "-v", f"{cache_root}/gem:/root/.gem",
                "-e", "HF_HOME=/root/.cache/huggingface",
                "-e", "HF_HUB_CACHE=/root/.cache/huggingface/hub",
                "-e", "TRANSFORMERS_CACHE=/root/.cache/huggingface",
                "-e", "PIP_CACHE_DIR=/root/.cache/pip",
                "-e", "TORCH_HOME=/root/.cache/torch",
                "-e", "UV_CACHE_DIR=/root/.cache/uv",
                "-e", "CARGO_HOME=/root/.cargo",
                "-e", "GOPATH=/root/go",
                "-e", "GOMODCACHE=/root/go/pkg/mod",
                "-e", "GOCACHE=/root/.cache/go-build",
                "-e", "npm_config_cache=/root/.npm",
                "-e", "GEM_HOME=/root/.gem",
            ]

        proxy = os.getenv("TB2_CONTAINER_PROXY", "").strip()
        if proxy:
            cmd += [
                "--add-host=host.docker.internal:host-gateway",
                "-e", f"HTTPS_PROXY={proxy}",
                "-e", f"HTTP_PROXY={proxy}",
                "-e", f"https_proxy={proxy}",
                "-e", f"http_proxy={proxy}",
                "-e", "NO_PROXY=localhost,127.0.0.1",
                "-e", "no_proxy=localhost,127.0.0.1",
            ]
        cmd += [
            self.docker_image,
            "sleep", "infinity",
        ]
        logger.info("[%s] docker run: %s", self.task_id, shlex.join(cmd))
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"docker run failed (rc={result.returncode}): "
                f"{(result.stderr or result.stdout or '').strip()[-2000:]}"
            )
        cid = (result.stdout or "").strip()
        if not cid:
            raise RuntimeError("docker run returned empty container id")
        return cid

    def _prepare_dirs(self) -> None:
        if not self.container_id:
            raise RuntimeError("container_id unset; _docker_run() not called")
        cmd = [
            DOCKER_EXECUTABLE, "exec", self.container_id,
            "mkdir", "-p", CONTAINER_VERIFIER_DIR, CONTAINER_TEST_DIR,
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"mkdir {CONTAINER_VERIFIER_DIR}/{CONTAINER_TEST_DIR} failed "
                f"(rc={result.returncode}): "
                f"{(result.stderr or result.stdout or '').strip()}"
            )

    def _copy_tests_into_container(self) -> None:
        if not self.container_id:
            raise RuntimeError("container_id unset; _docker_run() not called")
        tests_dir = self.task_dir / "tests"
        if not tests_dir.is_dir():
            raise FileNotFoundError(f"tests/ dir missing at {tests_dir}")
        # Trailing "/." copies dir CONTENTS into /tests/ rather than the dir
        # itself; pathlib.Path would strip "/." during normalization, so
        # construct the source path as a plain string here.
        self._docker_cp(f"{tests_dir}/.", f"{self.container_id}:{CONTAINER_TEST_DIR}/")

    @staticmethod
    def _docker_cp(src: str, dst: str) -> None:
        cmd = [DOCKER_EXECUTABLE, "cp", src, dst]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"docker cp {src} -> {dst} failed (rc={result.returncode}): "
                f"{(result.stderr or result.stdout or '').strip()[-500:]}"
            )


__all__ = [
    "DockerSession",
    "CLIENT_CWD",
    "CONTAINER_TEST_DIR",
    "CONTAINER_LOGS_PATH",
    "CONTAINER_VERIFIER_DIR",
    "CONTAINER_REWARD_FILE",
]
