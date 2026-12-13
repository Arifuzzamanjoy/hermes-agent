import subprocess
import os
import sys
from pathlib import Path

import pytest

from evolution.core.sandbox import CommandGate, Sandbox, run_in_sandbox, sandbox_env


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("VALUE = 1\n")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "junk.pyc").write_text("x")
    return root


def test_copy_mode_skips_caches_and_never_touches_the_original(repo):
    with Sandbox(repo, {"pkg/mod.py": "VALUE = 2\n", "pkg/new.py": "X = 1\n"}) as box:
        assert box.mode == "copy"
        assert box.read("pkg/mod.py") == "VALUE = 2\n"
        assert not (box.root / "__pycache__").exists()
        root = box.root
    assert (repo / "pkg" / "mod.py").read_text() == "VALUE = 1\n"
    assert not (repo / "pkg" / "new.py").exists()
    assert not root.exists()


def test_git_mode_clones_head_and_leaves_the_checkout_alone(repo):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(git + ["add", "pkg"], cwd=repo, check=True)
    subprocess.run(git + ["commit", "-qm", "init"], cwd=repo, check=True)
    before = subprocess.run(["git", "status", "--short"], cwd=repo, capture_output=True, text=True).stdout
    with Sandbox(repo, {"pkg/mod.py": "VALUE = 3\n"}) as box:
        assert box.mode == "git"
        assert box.read("pkg/mod.py") == "VALUE = 3\n"
    after = subprocess.run(["git", "status", "--short"], cwd=repo, capture_output=True, text=True).stdout
    assert before == after
    assert (repo / "pkg" / "mod.py").read_text() == "VALUE = 1\n"


def test_paths_cannot_escape_the_sandbox(repo):
    with Sandbox(repo) as box:
        with pytest.raises(ValueError):
            box.write("../outside.py", "x")


def test_environment_drops_secrets_and_blocks_proxies(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    env = sandbox_env(tmp_path)
    assert "OPENROUTER_API_KEY" not in env
    assert env["HOME"].startswith(str(tmp_path))
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:9"


def test_home_and_tmpdir_are_outside_the_repo_copy(repo):
    # Test suites such as hermes-agent's fail when tmp_path or a home lands inside the checkout.
    probe = f'{sys.executable} -c "import os, tempfile; print(os.environ[\'HOME\']); print(tempfile.gettempdir())"'
    with Sandbox(repo) as box:
        result = box.run(probe, timeout=60)
        assert result.ok, result.tail()
        root = str(box.root.resolve())
        for line in result.stdout.split():
            assert not str(Path(line).resolve()).startswith(root + os.sep)
        assert not (box.root / ".sandbox-tmp").exists() and not (box.root / ".sandbox-home").exists()


def test_commands_run_inside_the_copy_and_time_out(repo):
    probe = f'{sys.executable} -c "import os, pkg.mod; print(os.getcwd(), pkg.mod.VALUE)"'
    result = run_in_sandbox(repo, {"pkg/mod.py": "VALUE = 7\n", "pkg/__init__.py": ""}, probe, timeout=60)
    assert result.ok, result.tail()
    assert result.stdout.strip().endswith("7")
    assert str(repo) not in result.stdout
    slow = run_in_sandbox(repo, {}, [sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)
    assert slow.timed_out and not slow.ok


def test_command_gate_needs_a_passing_baseline(repo):
    check = f'{sys.executable} -c "import pkg.mod, sys; sys.exit(0 if pkg.mod.VALUE < 5 else 1)"'
    (repo / "pkg" / "__init__.py").write_text("")
    gate = CommandGate(repo, check, timeout=60)
    assert gate.check({"pkg/mod.py": "VALUE = 2\n"})[0]
    ok, note = gate.check({"pkg/mod.py": "VALUE = 9\n"})
    assert not ok and "failed" in note
    broken = CommandGate(repo, f'{sys.executable} -c "import sys; sys.exit(3)"', timeout=60)
    ok, note = broken.check({})
    assert not ok and "already fails" in note
