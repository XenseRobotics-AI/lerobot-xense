"""Hardware-free regression tests for paired wheel and scheduling checks."""

import errno
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import verify_elite_install as verify


def test_install_rejects_incomplete_wheel_pair(tmp_path):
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
        "conda": "exit 0",
        "python": 'if [[ "$1 $2 $3" == "-m pip wheel" ]]; then touch "${!#}/libpyelite-test.whl"; fi',
        "uv": 'if [[ "$*" == *".whl"* ]]; then touch "$CONDA_PREFIX/installed"; exit 1; fi',
        "sudo": 'touch "$CONDA_PREFIX/privileged"; exit 1',
    }.items():
        executable = bin_dir / name
        executable.write_text(f"#!/bin/bash\n{command}\n")
        executable.chmod(0o755)
    result = subprocess.run(
        ["bash", "setup_env.sh", "--install", "--elite"],
        cwd=tmp_path,
        env={
            "HOME": str(tmp_path),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "CONDA_PREFIX": str(tmp_path),
            "CONDA_DEFAULT_ENV": "test-elite",
        },
        text=True,
        capture_output=True,
    )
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
