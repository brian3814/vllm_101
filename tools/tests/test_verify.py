import subprocess

import pytest
from llm_tools import verify
from llm_tools.verify import Result, Status


def completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12.8", (12, 8)),
        ("13.0", (13, 0)),
        ("0.35.0+cu128", (0, 35, 0)),
        ("2.14.0rc1", (2, 14, 0)),
        ("", ()),
    ],
)
def test_parse_version(text, expected):
    assert verify.parse_version(text) == expected


def test_cuda_version_comparison():
    assert verify.parse_version("12.6") < verify.MIN_TORCH_CUDA
    assert verify.parse_version("12.8") >= verify.MIN_TORCH_CUDA
    assert verify.parse_version("13.0") >= verify.MIN_TORCH_CUDA


def test_nvidia_smi_ok(monkeypatch):
    monkeypatch.setattr(verify.shutil, "which", lambda _: "/usr/lib/wsl/lib/nvidia-smi")
    monkeypatch.setattr(
        verify, "run", lambda *a, **k: completed("NVIDIA GeForce RTX 5070, 12227 MiB, 610.88\n")
    )
    result = verify.check_nvidia_smi()
    assert result.status is Status.OK
    assert "RTX 5070" in result.detail


def test_nvidia_smi_missing(monkeypatch):
    monkeypatch.setattr(verify.shutil, "which", lambda _: None)
    assert verify.check_nvidia_smi().status is Status.FAIL


def test_nvidia_smi_error(monkeypatch):
    monkeypatch.setattr(verify.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(verify, "run", lambda *a, **k: completed(stderr="NVML error", returncode=9))
    result = verify.check_nvidia_smi()
    assert result.status is Status.FAIL
    assert "NVML" in result.detail


def test_docker_gpu_failure_shows_last_stderr_line(monkeypatch):
    monkeypatch.setattr(verify.shutil, "which", lambda _: "/usr/bin/docker")
    stderr = "pulling...\ncould not select device driver"
    monkeypatch.setattr(verify, "run", lambda *a, **k: completed(stderr=stderr, returncode=125))
    result = verify.check_docker_gpu()
    assert result.status is Status.FAIL
    assert result.detail == "could not select device driver"


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/home/me/.local/bin/az", Status.OK),
        ("/mnt/c/Program Files/Microsoft SDKs/Azure/CLI2/wbin/az", Status.WARN),
        (None, Status.FAIL),
    ],
)
def test_check_cli(monkeypatch, path, status):
    monkeypatch.setattr(verify.shutil, "which", lambda _: path)
    assert verify.check_cli("az").status is status


def test_read_mem_total_gib():
    meminfo = "MemTotal:       24576000 kB\nMemFree:  100 kB\n"
    assert verify.read_mem_total_gib(meminfo) == pytest.approx(23.44, abs=0.01)


def test_read_mem_total_gib_missing():
    with pytest.raises(ValueError):
        verify.read_mem_total_gib("MemFree: 1 kB\n")


def test_hf_token_from_env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    assert verify.check_hf_token().status is Status.OK


def test_hf_token_from_file(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert verify.check_hf_token().status is Status.WARN
    (tmp_path / "token").write_text("hf_x")
    assert verify.check_hf_token().status is Status.OK


def test_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/opt/ros/lyrical/lib/python3.14/site-packages")
    assert verify.check_pythonpath().status is Status.WARN
    monkeypatch.delenv("PYTHONPATH")
    assert verify.check_pythonpath().status is Status.OK


def test_crashing_check_becomes_fail():
    def boom() -> Result:
        raise RuntimeError("bad")

    results = verify.run_checks([boom, lambda: Result("x", Status.OK, "")])
    assert [r.status for r in results] == [Status.FAIL, Status.OK]
    assert "bad" in results[0].detail


def test_exit_code():
    ok = Result("a", Status.OK, "")
    warn = Result("b", Status.WARN, "")
    fail = Result("c", Status.FAIL, "")
    assert verify.exit_code([ok, warn]) == 0
    assert verify.exit_code([ok, fail]) == 1


def test_skip_docker():
    with_docker = verify.all_checks()
    without = verify.all_checks(skip_docker=True)
    assert len(with_docker) - len(without) == 1
    assert verify.check_docker_gpu not in without
