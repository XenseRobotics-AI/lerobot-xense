"""Hardware-free regression tests for paired wheel and scheduling checks."""

import errno
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import verify_elite_install as verify


@pytest.fixture
def install_env(tmp_path):
    shutil.copy(verify.ROOT / "setup_env.sh", tmp_path)
    (tmp_path / "conda_environment.yaml").touch()
    for path in ("libpyelite/vendor/elite_cs_sdk/CMakeLists.txt", "xense-roboguard/pyproject.toml"):
        file = tmp_path / "third_party" / path
        file.parent.mkdir(parents=True)
        file.touch()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, command in {
        "uname": "echo Linux",
        "lsb_release": "echo 24.04",
        "conda": 'echo "$*" >> "$HOME/conda-calls"',
        "python": 'if [[ "$1 $2 $3" == "-m pip wheel" ]]; then touch "${!#}/libpyelite-test.whl"; fi',
        "uv": 'if [[ "$*" == *".whl"* ]]; then touch "$CONDA_PREFIX/installed"; exit 1; fi',
        "sudo": 'touch "$CONDA_PREFIX/privileged"; exit 1',
    }.items():
        executable = bin_dir / name
        executable.write_text(f"#!/bin/bash\n{command}\n")
        executable.chmod(0o755)
    return {
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CONDA_PREFIX": str(tmp_path),
        "CONDA_DEFAULT_ENV": "test-elite",
    }


def run_installer(tmp_path, env, *args):
    return subprocess.run(
        ["bash", "setup_env.sh", "--install", *args],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )


@pytest.mark.parametrize("selector", ["--elite", "--core"])
@pytest.mark.parametrize("root", ["base", "CONDA_EXE", "MAMBA_ROOT_PREFIX"])
def test_base_is_rejected_before_package_changes(tmp_path, install_env, selector, root):
    if root == "base":
        install_env["CONDA_DEFAULT_ENV"] = "base"
    else:
        install_env["CONDA_DEFAULT_ENV"] = str(tmp_path)
        install_env[root] = str(tmp_path / "bin/conda") if root == "CONDA_EXE" else str(tmp_path)
    result = run_installer(tmp_path, install_env, selector)
    assert result.returncode != 0
    assert "conda activate lerobot-xense" in result.stdout
    assert not (tmp_path / "conda-calls").exists()


def test_install_help_available_in_base(tmp_path, install_env):
    install_env["CONDA_DEFAULT_ENV"] = "base"
    result = run_installer(tmp_path, install_env, "--help")
    assert result.returncode == 0
    assert "--elite" in result.stdout
    assert not (tmp_path / "conda-calls").exists()


def test_install_rejects_missing_prefix_or_mismatched_python(tmp_path, install_env):
    install_env.pop("CONDA_PREFIX")
    assert run_installer(tmp_path, install_env, "--elite").returncode != 0
    other = tmp_path / "other" / "bin"
    other.mkdir(parents=True)
    shutil.copy(tmp_path / "bin" / "python", other)
    install_env["CONDA_PREFIX"] = str(other.parent)
    result = run_installer(tmp_path, install_env, "--elite")
    assert result.returncode != 0
    assert "Python does not match" in result.stdout
    assert not (tmp_path / "conda-calls").exists()


def test_install_rejects_incomplete_wheel_pair(tmp_path, install_env):
    result = run_installer(tmp_path, install_env, "--elite")
    calls = (tmp_path / "conda-calls").read_text().splitlines()
    assert calls == [
        f"env update -f {tmp_path}/conda_environment.yaml -p {tmp_path}",
        f"env config vars set PYTHONNOUSERSITE=1 -p {tmp_path}",
    ]
    assert result.returncode != 0
    assert "Expected one wheel for each" in result.stdout
    assert not (tmp_path / "installed").exists()
    assert not (tmp_path / "privileged").exists()


@pytest.mark.parametrize("checkout", [verify.ELITE, verify.GUARD])
def test_wrong_native_revision_is_rejected(checkout):
    wheel = SimpleNamespace(__name__=checkout.name, _native=SimpleNamespace(__file__="old.so", BUILD_REVISION="old"))
    with pytest.raises(SystemExit, match=f"Expected {checkout.name} new"):
        verify.verify_wheel(wheel, checkout, {checkout: "new"})


def test_permission_fallback_and_strict_check(monkeypatch, capsys):
    monkeypatch.setattr(verify, "verify_wheel", lambda *_: None)
    native = SimpleNamespace(
        PairedServo=object,
        JointStep=SimpleNamespace(intercepted_translation_gap=0),
        probe_sender_scheduling=lambda _: SimpleNamespace(policy=0, priority=0, error=errno.EPERM),
    )
    elite = SimpleNamespace(_native=native, EliteDriverConfig=lambda: SimpleNamespace(sender_rt_priority=40))
    monkeypatch.setitem(sys.modules, "libpyelite", elite)
    monkeypatch.setitem(sys.modules, "xense_roboguard", SimpleNamespace(Station=object, StepStatus=object))
    verify.verify_install({}, require_rt=False)
    assert "Sender scheduling failed" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="Sender scheduling failed"):
        verify.verify_install({}, require_rt=True)
