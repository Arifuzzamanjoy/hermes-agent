"""Run a target repo's own commands on a throwaway copy with candidate files in it.

Phase 3 can run hermes-agent's tests against an evolved prompt, and Phase 4
must run a tool's tests against evolved code, without touching the user's
checkout. A ``Sandbox`` is a fresh copy of the repo:

- a git checkout is cloned with ``git clone --shared`` (fast, reads the
  original's objects, writes nothing into it), so the copy is the committed
  ``HEAD``; candidate files are then written on top;
- anything else is copied, skipping VCS, cache and virtualenv folders.

Commands run in that copy with a minimal environment: no inherited API keys
or tokens, ``HOME`` and ``TMPDIR`` in the sandbox's scratch folder (beside the copy,
not inside it), and HTTP proxies
pointed at a closed local port so ordinary HTTP clients cannot reach the
network (localhost still works). This is a guard against accidents, not a
security boundary: evolved code runs with the user's permissions, so the
code gates (``evolution.code.gates``) reject risky changes before anything
runs, and the README says to use a container for untrusted targets.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache",
              ".ruff_cache", ".tox", "dist", "build", ".eggs"}
_ENV_KEEP = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "VIRTUAL_ENV", "CONDA_PREFIX")
_CLOSED_PROXY = "http://127.0.0.1:9"


@dataclass
class RunResult:
    command: str
    returncode: Optional[int]
    stdout: str
    stderr: str
    seconds: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def tail(self, lines: int = 20) -> str:
        text = (self.stdout + ("\n" + self.stderr if self.stderr.strip() else "")).strip()
        return "\n".join(text.splitlines()[-lines:])


def sandbox_env(root: Path, extra: Optional[dict] = None, block_network: bool = True) -> dict:
    """Minimal environment whose ``HOME`` and ``TMPDIR`` live under ``root``.

    ``root`` should be a scratch folder, not the repo copy itself: test suites
    (hermes-agent's among them) refuse temp dirs or homes inside the checkout.
    """
    env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
    home, tmp = root / ".sandbox-home", root / ".sandbox-tmp"
    home.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    env.update(HOME=str(home), TMPDIR=str(tmp), TERM="dumb", PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED="0", CI="1", NO_COLOR="1")
    if block_network:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env[key] = _CLOSED_PROXY
        env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1,::1"
    env.update(extra or {})
    return env


def _is_git_checkout(repo: Path) -> bool:
    return (repo / ".git").exists() and shutil.which("git") is not None


class Sandbox:
    """A throwaway copy of ``repo``. Use as a context manager; the copy is deleted on exit."""

    def __init__(self, repo: Path, files: Optional[dict[str, str]] = None, *, mode: str = "auto",
                 block_network: bool = True, env: Optional[dict] = None, keep: bool = False):
        if mode not in ("auto", "git", "copy"):
            raise ValueError(f"unknown sandbox mode {mode!r}")
        self.repo = Path(repo).resolve()
        self.mode = ("git" if _is_git_checkout(self.repo) else "copy") if mode == "auto" else mode
        self.files = dict(files or {})
        self.block_network = block_network
        self.extra_env = env or {}
        self.keep = keep
        self._tmp: Optional[Path] = None
        self.root: Optional[Path] = None

    def __enter__(self) -> "Sandbox":
        self._tmp = Path(tempfile.mkdtemp(prefix="evolution-sandbox-"))
        self.root = self._tmp / "repo"
        if self.mode == "git":
            subprocess.run(["git", "clone", "--quiet", "--shared", "--no-hardlinks", str(self.repo), str(self.root)],
                           check=True, capture_output=True, text=True)
        else:
            shutil.copytree(self.repo, self.root, symlinks=True,
                            ignore=lambda _dir, names: [n for n in names if n in _SKIP_DIRS])
        for rel, text in self.files.items():
            self.write(rel, text)
        return self

    def __exit__(self, *exc) -> None:
        if self._tmp and not self.keep:
            shutil.rmtree(self._tmp, ignore_errors=True)

    def path(self, rel: str) -> Path:
        target = (self.root / rel).resolve()
        if self.root.resolve() not in target.parents and target != self.root.resolve():
            raise ValueError(f"{rel!r} is outside the sandbox")
        return target

    def write(self, rel: str, text: str) -> None:
        target = self.path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def read(self, rel: str) -> str:
        return self.path(rel).read_text(encoding="utf-8")

    def run(self, command: Union[str, Sequence[str]], timeout: float = 600, cwd: Optional[str] = None) -> RunResult:
        """Run ``command`` (a shell string or an argv list) in the sandbox; kill it and its children on timeout."""
        shell = isinstance(command, str)
        label = command if shell else " ".join(command)
        start = time.time()
        proc = subprocess.Popen(command, shell=shell, cwd=str(self.path(cwd) if cwd else self.root),
                                env=sandbox_env(self._tmp, self.extra_env, self.block_network),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        try:
            out, err = proc.communicate(timeout=timeout)
            return RunResult(label, proc.returncode, out, err, time.time() - start)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            out, err = proc.communicate()
            return RunResult(label, None, out, err, time.time() - start, timed_out=True)


def run_in_sandbox(repo: Path, files: dict[str, str], command: Union[str, Sequence[str]], timeout: float = 600,
                   **kwargs) -> RunResult:
    with Sandbox(repo, files, **kwargs) as box:
        return box.run(command, timeout=timeout)


@dataclass
class CommandGate:
    """A user command (tests, a benchmark) that must pass on the candidate.

    The command first runs on the unchanged repo: if the baseline already
    fails, the gate cannot tell anything and reports so instead of blaming
    the candidate.
    """

    repo: Path
    command: str
    timeout: float = 600
    _baseline: Optional[RunResult] = None

    def baseline(self) -> RunResult:
        if self._baseline is None:
            self._baseline = run_in_sandbox(self.repo, {}, self.command, self.timeout)
        return self._baseline

    def check(self, files: dict[str, str]) -> tuple[bool, str]:
        base = self.baseline()
        if not base.ok:
            return False, f"`{self.command}` already fails on the unchanged repo:\n{base.tail()}"
        result = run_in_sandbox(self.repo, files, self.command, self.timeout)
        if result.timed_out:
            return False, f"`{self.command}` timed out after {self.timeout:.0f}s"
        if not result.ok:
            return False, f"`{self.command}` failed (exit {result.returncode}):\n{result.tail()}"
        return True, f"`{self.command}` passed in {result.seconds:.1f}s"
