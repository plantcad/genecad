"""Check installer routing without downloading or changing an environment."""

import os
import subprocess
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def installer_commands(tmp_path):
    commands = tmp_path / "bin"
    commands.mkdir()
    uname = commands / "uname"
    uname.write_text(
        '#!/bin/bash\ncase "$1" in -s) echo Linux ;; -m) echo "$TEST_ARCH" ;; esac\n'
    )
    uname.chmod(0o755)
    uv = commands / "uv"
    uv.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$TEST_UV_LOG"\n')
    uv.chmod(0o755)
    nvidia_smi = commands / "nvidia-smi"
    nvidia_smi.write_text('#!/bin/bash\necho "$TEST_COMPUTE_CAP"\n')
    nvidia_smi.chmod(0o755)
    nvcc = commands / "nvcc"
    nvcc.write_text(
        '#!/bin/bash\necho "Cuda compilation tools, release 12.8, V12.8.93"\n'
    )
    nvcc.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{commands}:{os.environ['PATH']}",
        "TEST_UV_LOG": str(tmp_path / "uv.log"),
        "TEST_COMPUTE_CAP": "9.0",
    }
    environment.pop("CUDA_HOME", None)
    return tmp_path, environment


def test_arm_release_installer_routes_help_without_installing(installer_commands):
    root, environment = installer_commands
    environment["TEST_ARCH"] = "aarch64"
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install_release.sh"), "--help"],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "install_arm64.sh" in result.stdout
    assert "--wheel-dir" in result.stdout
    assert not (root / "uv.log").exists()


def test_x86_release_installer_keeps_release_and_mamba_installation(installer_commands):
    root, environment = installer_commands
    environment.update(TEST_ARCH="x86_64", GENECAD_VERSION="0.7.0")
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install_release.sh")],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "GPU architecture: default" in result.stdout
    commands = (root / "uv.log").read_text().splitlines()
    assert len(commands) == 2
    assert (
        "genecad[torch] @ https://github.com/plantcad/genecad/releases/download/v0.7.0/"
        in commands[0]
    )
    assert "transformers<5" in commands[0]
    assert "--no-build-isolation" in commands[1]
    assert "mamba@v2.2.4" in commands[1]
    assert "causal-conv1d@v1.5.0.post8" in commands[1]


def test_blackwell_release_installer_uses_prebuilt_wheels(installer_commands):
    root, environment = installer_commands
    environment.update(
        TEST_ARCH="x86_64", TEST_COMPUTE_CAP="12.0", GENECAD_VERSION="0.7.0"
    )
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install_release.sh")],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "GPU architecture: blackwell (compute capability 12.0)" in result.stdout
    # Nothing is compiled, so no CUDA toolkit is selected.
    assert "Using CUDA toolkit" not in result.stdout
    commands = (root / "uv.log").read_text().splitlines()
    assert len(commands) == 2
    # The released wheel predates the `torch-blackwell` extra, so the installer
    # names its contents; the extras in pyproject.toml must stay in step.
    assert "genecad[torch] @" not in commands[0]
    assert "torch==2.9.1" in commands[0]
    assert "flash_attn-2.8.3+cu12torch2.9" in commands[0]
    assert "transformers<5" in commands[0]
    assert "mamba_ssm-2.3.2.post1+cu12torch2.9" in commands[1]
    assert "causal_conv1d-1.6.2.post1+cu12torch2.9" in commands[1]


def test_release_installer_rejects_unknown_gpu_architecture(installer_commands):
    root, environment = installer_commands
    environment.update(TEST_ARCH="x86_64", GENECAD_GPU_ARCH="hopper")
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install_release.sh")],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "GENECAD_GPU_ARCH" in result.stderr
    assert not (root / "uv.log").exists()


def test_x86_release_installer_stops_on_old_glibc(installer_commands):
    root, environment = installer_commands
    ldd = root / "bin" / "ldd"
    ldd.write_text('#!/bin/bash\necho "ldd (GNU libc) 2.28"\n')
    ldd.chmod(0o755)
    environment["TEST_ARCH"] = "x86_64"
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install_release.sh")],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "glibc 2.28" in result.stderr
    assert "container image" in result.stderr
    assert not (root / "uv.log").exists()


def test_arm_installer_rejects_x86_before_installing(installer_commands):
    root, environment = installer_commands
    environment["TEST_ARCH"] = "x86_64"
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install_arm64.sh")],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "requires Linux aarch64" in result.stderr
    assert not (root / "uv.log").exists()


def test_arm_installer_reports_missing_option_value(installer_commands):
    root, environment = installer_commands
    environment["TEST_ARCH"] = "aarch64"
    result = subprocess.run(
        ["bash", str(SCRIPTS / "install_arm64.sh"), "--venv"],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "Missing value for --venv" in result.stderr
    assert not (root / "uv.log").exists()


def test_cpu_install_check_defers_native_imports_that_initialize_cuda(monkeypatch):
    from scripts import check_install

    monkeypatch.setattr(check_install.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(check_install, "version", lambda name: "installed")

    def fail_native_import(name):
        pytest.fail(f"CPU check attempted CUDA-dependent import: {name}")

    monkeypatch.setattr(check_install, "import_module", fail_native_import)
    report = check_install.check_install(imports_only=True)
    assert report["status"] == "imports_only"
    assert report["native_cuda_imports"] == "deferred_no_gpu"
    with pytest.raises(RuntimeError, match="CUDA GPU unavailable"):
        check_install.check_install()
