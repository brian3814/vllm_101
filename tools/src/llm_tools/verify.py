"""Environment check for the vllm_101 project.

Run with `make verify` (or `uv run llm-verify`). Each check returns OK / WARN / FAIL;
the exit code is 1 if any check FAILs. WARN means "works, but fix it before it bites".
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

DOCKER_CUDA_IMAGE = "nvidia/cuda:12.8.0-base-ubuntu24.04"
MIN_TORCH_CUDA = (12, 8)  # Blackwell (sm_120) needs CUDA >= 12.8
MIN_RAM_GIB = 22  # .wslconfig memory=24GB shows up as ~23 GiB
CLI_TOOLS = ["git", "uv", "kubectl", "helm", "k9s", "terraform", "az", "jq"]


class Status(Enum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class Result:
    name: str
    status: Status
    detail: str


def run(cmd: list[str], timeout: float = 30) -> subprocess.CompletedProcess[str]:
    """Run a command and capture output. Separate function so tests can replace it."""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def parse_version(text: str) -> tuple[int, ...]:
    """'12.8' -> (12, 8); '0.35.0+cu128' -> (0, 35, 0); '2.14.0rc1' -> (2, 14, 0)."""
    parts: list[int] = []
    for piece in text.split("+")[0].split("."):
        match = re.match(r"\d+", piece)
        if match is None:
            break
        parts.append(int(match.group()))
    return tuple(parts)


# --- checks -----------------------------------------------------------------------------


def check_nvidia_smi() -> Result:
    name = "nvidia-smi"
    if shutil.which("nvidia-smi") is None:
        return Result(name, Status.FAIL, "not found (WSL gets it from the Windows driver)")
    try:
        proc = run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ]
        )
    except subprocess.TimeoutExpired:
        return Result(name, Status.FAIL, "timed out")
    if proc.returncode != 0 or not proc.stdout.strip():
        return Result(name, Status.FAIL, proc.stderr.strip() or "no GPU reported")
    gpus = [line.strip() for line in proc.stdout.strip().splitlines()]
    return Result(name, Status.OK, "; ".join(gpus))


def check_torch() -> Result:
    name = "torch + CUDA"
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return Result(name, Status.FAIL, "torch not installed (run `make setup`)")
    if not torch.cuda.is_available():
        return Result(name, Status.FAIL, f"torch {torch.__version__}: CUDA not available")
    cuda = torch.version.cuda or "?"
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    detail = f"torch {torch.__version__}, CUDA {cuda}, {torch.cuda.get_device_name(0)} ({arch})"
    if parse_version(cuda) < MIN_TORCH_CUDA:
        return Result(name, Status.FAIL, f"{detail}: need CUDA >= 12.8 for Blackwell")
    if arch not in torch.cuda.get_arch_list():
        return Result(name, Status.FAIL, f"{detail}: wheel has no kernels for {arch}")
    return Result(name, Status.OK, detail)


def check_vllm() -> Result:
    name = "vllm"
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return Result(name, Status.FAIL, "not installed (run `make setup`)")
    return Result(name, Status.OK, version)


def check_docker_gpu() -> Result:
    name = "docker --gpus"
    if shutil.which("docker") is None:
        return Result(name, Status.FAIL, "docker not found")
    try:
        proc = run(
            ["docker", "run", "--rm", "--gpus", "all", DOCKER_CUDA_IMAGE, "nvidia-smi", "-L"],
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return Result(name, Status.FAIL, "timed out (first run pulls the image)")
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        return Result(name, Status.FAIL, lines[-1] if lines else "failed")
    return Result(name, Status.OK, proc.stdout.strip().splitlines()[0])


def check_cli(tool: str) -> Result:
    path = shutil.which(tool)
    if path is None:
        return Result(tool, Status.FAIL, "not found")
    if path.startswith("/mnt/"):
        # A Windows binary leaking in through WSL interop PATH: slow and uses Windows config.
        return Result(tool, Status.WARN, f"Windows binary ({path}); install the Linux one")
    return Result(tool, Status.OK, path)


def read_mem_total_gib(meminfo: str) -> float:
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024 / 1024
    raise ValueError("MemTotal not found")


def check_ram() -> Result:
    name = "RAM"
    try:
        gib = read_mem_total_gib(Path("/proc/meminfo").read_text())
    except (OSError, ValueError) as exc:
        return Result(name, Status.WARN, f"cannot read /proc/meminfo: {exc}")
    detail = f"{gib:.1f} GiB"
    if gib < MIN_RAM_GIB:
        return Result(name, Status.WARN, f"{detail}: set memory=24GB in .wslconfig")
    return Result(name, Status.OK, detail)


def check_hf_token() -> Result:
    name = "HF token"
    if os.environ.get("HF_TOKEN"):
        return Result(name, Status.OK, "HF_TOKEN is set")
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    if (hf_home / "token").is_file():
        return Result(name, Status.OK, f"{hf_home / 'token'}")
    return Result(name, Status.WARN, "none (needed for gated models): run `hf auth login`")


def check_pythonpath() -> Result:
    """A global PYTHONPATH (e.g. from ROS) injects foreign packages into the project venv."""
    name = "PYTHONPATH"
    value = os.environ.get("PYTHONPATH")
    if value:
        return Result(name, Status.WARN, f"set to {value}; unset it for this project")
    return Result(name, Status.OK, "not set")


def all_checks(skip_docker: bool = False) -> list[Callable[[], Result]]:
    checks: list[Callable[[], Result]] = [
        check_pythonpath,
        check_nvidia_smi,
        check_torch,
        check_vllm,
    ]
    if not skip_docker:
        checks.append(check_docker_gpu)
    checks += [lambda t=t: check_cli(t) for t in CLI_TOOLS]
    checks += [check_ram, check_hf_token]
    return checks


def run_checks(checks: list[Callable[[], Result]]) -> list[Result]:
    results = []
    for check in checks:
        try:
            results.append(check())
        except Exception as exc:  # a broken check must not hide the others
            name = getattr(check, "__name__", "check")
            results.append(Result(name, Status.FAIL, f"crashed: {exc!r}"))
    return results


def exit_code(results: list[Result]) -> int:
    return 1 if any(r.status is Status.FAIL for r in results) else 0


COLORS = {Status.OK: "\033[32m", Status.WARN: "\033[33m", Status.FAIL: "\033[31m"}


def format_result(result: Result, color: bool) -> str:
    label = f"{result.status.value:<4}"
    if color:
        label = f"{COLORS[result.status]}{label}\033[0m"
    return f"[{label}] {result.name:<14} {result.detail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the local vllm_101 environment.")
    parser.add_argument("--skip-docker", action="store_true", help="skip the docker GPU check")
    args = parser.parse_args(argv)

    results = run_checks(all_checks(skip_docker=args.skip_docker))
    color = sys.stdout.isatty()
    for result in results:
        print(format_result(result, color))
    counts = {s: sum(r.status is s for r in results) for s in Status}
    print(f"\n{counts[Status.OK]} ok, {counts[Status.WARN]} warn, {counts[Status.FAIL]} fail")
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
