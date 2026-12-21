import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_bootstrap_isolates_the_megatron_and_qwen4_environments(tmp_path):
    source = Path(__file__).resolve().parents[1]
    for directory in ("scripts", "configs", "vendor/verl/.git", "bin", ".venv"):
        (tmp_path / directory).mkdir(parents=True)
    bootstrap = tmp_path / "scripts/bootstrap.sh"
    shutil.copyfile(source / "scripts/bootstrap.sh", bootstrap)
    pins = source / "configs/runtime.json"
    shutil.copyfile(pins, tmp_path / "configs/runtime.json")
    commit = json.loads(pins.read_text())["verl_commit"]
    git = tmp_path / "bin/git"
    git.write_text(f"#!/bin/sh\nprintf '%s\\n' '{commit}'\n")
    git.chmod(0o755)
    uv = tmp_path / "bin/uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "print(json.dumps([os.environ['UV_PROJECT_ENVIRONMENT'], sys.argv[1:]]))\n"
    )
    uv.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")

    def launch(backend, **settings):
        return subprocess.run(
            ["bash", str(bootstrap), backend],
            env=dict(env, **settings),
            capture_output=True,
            text=True,
        )

    result = launch("megatron", LONG_HORIZON_MEGATRON_ENV="env with spaces")
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(calls) == 2
    expected = tmp_path / "vendor/verl/env with spaces"
    assert {environment for environment, _ in calls} == {str(expected)}
    assert calls[1][1][:4] == [
        "pip",
        "install",
        "--python",
        str(expected / "bin/python"),
    ]

    (tmp_path / "vendor/verl/alias").symlink_to(
        tmp_path / ".venv", target_is_directory=True
    )
    for path in ("../../.venv", "alias", "../../.venv-qwen4", "../../.sandbox-env"):
        result = launch("megatron", LONG_HORIZON_MEGATRON_ENV=path)
        assert result.returncode != 0
        assert "requires a separate environment" in result.stderr
        assert not result.stdout

    qwen4 = launch("qwen4")
    assert qwen4.returncode == 0, qwen4.stderr
    calls = [json.loads(line) for line in qwen4.stdout.splitlines()]
    assert len(calls) == 2
    expected = tmp_path / ".venv-qwen4"
    assert {environment for environment, _ in calls} == {str(expected)}
    assert calls[0][1][:4] == [
        "sync",
        "--frozen",
        "--project",
        str(tmp_path / "configs/qwen4-runtime"),
    ]
    assert calls[1][1][:4] == [
        "pip",
        "install",
        "--python",
        str(expected / "bin/python"),
    ]

    fsdp = launch("fsdp")
    assert fsdp.returncode == 0, fsdp.stderr
    calls = [json.loads(line) for line in fsdp.stdout.splitlines()]
    sandbox = tmp_path / ".sandbox-env"
    assert [args for _, args in calls[2:]] == [
        [
            "venv",
            str(sandbox),
            "--python",
            str(tmp_path / ".venv/bin/python"),
            "--allow-existing",
        ],
        [
            "pip",
            "sync",
            "--python",
            str(sandbox / "bin/python"),
            str(tmp_path / "requirements/sandbox.txt"),
        ],
    ]
