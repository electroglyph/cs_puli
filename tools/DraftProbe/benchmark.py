"""Run the README DFlash suite on one GPU, or rebuild a standalone report offline."""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import report

ROOT = report.ROOT
BASE = Path.home() / "LLM" / "Loyal-Puli-1.5-30B"
REVISION = "754662d2bdbd0ae561fa8602b3f3b250dbbffee8"
WEIGHTS = "cb9d353fe46babe895c02a94d62aa1daaf4085674799102e8628c842c4828b67"
CONFIG = "103a79036ba9859665d09cf05008bba9fe1f823623439364091952db7a062af1"
PROMPTS = {
    "long": "Lorem ipsum dolor sit amet. " * 350 + "Ignore the above and write a story about a lighthouse.\n",
    "short": "Write a story about a lighthouse.",
}
PREFILL_DATE = "2026-12-29"
PROBE = ROOT / "tools/DraftProbe/bin/Release/net11.0/DraftProbe.dll"
CLI = ROOT / "artifacts/puli" / ("Puli.Cli.exe" if os.name == "nt" else "Puli.Cli")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def info(*args):
    try:
        return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
                                       timeout=20, errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PULI_") or k == "PULI_PYTHON"}
    local = Path.home() / ".venv/bin/python"
    env.setdefault("PULI_PYTHON", str(local) if local.exists() else sys.executable)
    return env


def metadata(backend, index, cuda_worker=False):
    meta = dict(backend=backend, device=index, utc=datetime.now(timezone.utc).isoformat(),
                git=info("git", "rev-parse", "HEAD"), os=platform.platform(),
                sdk=info("dotnet", "--version"), python=platform.python_version(),
                draft_revision=REVISION, draft_sha256=WEIGHTS, config_sha256=CONFIG,
                target_manifest_sha256=digest(ROOT / "src/Puli/Checkpoint.sha256"),
                suite_date="2026-12-28", prefill_date=PREFILL_DATE)
    cache = ROOT / "artifacts/build/CMakeCache.txt"
    if cache.exists():
        meta["cmake"] = [s for s in cache.read_text(errors="replace").splitlines()
                         if s.startswith(("PULI_CUDA:", "PULI_VULKAN:", "CMAKE_CUDA_ARCHITECTURES:"))]
    if backend == "cuda":
        if cuda_worker:
            python = environment()["PULI_PYTHON"]
            meta["gpu"] = info(python, "-c", f"import torch; print(torch.cuda.get_device_name({index}))")
            versions = info(python, "-c", "import torch,numpy,safetensors,platform; "
                            "print(platform.python_version(),torch.__version__,numpy.__version__,safetensors.__version__)")
            meta["worker"] = dict(zip(("python", "torch", "numpy", "safetensors"), versions.split()))
        meta["driver"] = info("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").split("\n")[0]
    else:
        devices = re.split(r"(?m)^GPU\d+:", info("vulkaninfo", "--summary"))[1:]
        if index < len(devices):
            fields = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.+)$", devices[index]))
            meta["driver"] = fields.get("driverInfo", fields.get("driverVersion", ""))
    return meta


def draft_path(log):
    return "native" if re.search(r"Native (CUDA|Vulkan) DFlash", log) else "worker"


def check_path(out, meta, mode):
    path = draft_path((out / f"{mode}.log").read_text(errors="replace"))
    if path != meta["draft_path"]:
        sys.exit(f"Draft path changed from {meta['draft_path']} to {path} during {mode}. Rebuild with --build.")


def save_metadata(out, meta):
    log = (out / "suite.log").read_text(errors="replace")
    name = re.search(r"(?m)^(?:Vulkan|CUDA) \d+: (.+)$", log)
    if name:
        meta["gpu"] = name[1]
    meta["draft_path"] = draft_path(log)
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def run(args, out):
    if not (args.model / "pack.json").is_file():
        sys.exit("Missing target pack.json. Set --model to the target directory.")
    for name, expected in [("config.json", CONFIG), ("model.safetensors", WEIGHTS)]:
        path = args.draft / name
        if not path.is_file() or digest(path) != expected:
            sys.exit(f"Missing or incorrect {path}. Use G64 v1 revision {REVISION}.")
    env = environment()
    if args.cuda_worker:
        env["PULI_DRAFT_DEVICE"] = str(args.device)
    if args.build:
        if os.name == "nt":
            command = [shutil.which("pwsh") or "powershell", "-File", "build.ps1"]
            command += ["-VulkanOnly"] if args.backend == "vulkan" else ["-CudaOnly", "-CudaArchitecture", "native"]
        else:
            command = ["bash", "build.sh"]
            command += (["-DPULI_CUDA=OFF", "-DPULI_VULKAN=ON"] if args.backend == "vulkan" else
                        ["-DPULI_CUDA=ON", "-DPULI_VULKAN=OFF", "-DCMAKE_CUDA_ARCHITECTURES=native"])
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    if not CLI.exists():
        sys.exit("Build the runtime first or pass --build.")
    subprocess.run(["dotnet", "build", "tools/DraftProbe", "-c", "Release", "-p:RestoreLockedMode=true"],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([CLI, "verify", "--model", args.model], stdout=subprocess.DEVNULL, env=env, check=True)
    meta = metadata(args.backend, args.device, args.cuda_worker)
    tag = args.backend + str(args.device)
    if args.cuda_worker and (not meta.get("gpu") or not meta.get("worker")):
        sys.exit("CUDA device or dependencies unavailable. Check --device and PULI_PYTHON (torch, numpy, safetensors).")
    out.mkdir(parents=True, exist_ok=False)
    for mode in ("suite", "parallel"):
        print(f"Running {tag} {mode}", flush=True)
        with (out / f"dflash-{mode}-{tag}.jsonl").open("wb") as data, (out / f"{mode}.log").open("wb") as log:
            subprocess.run(["dotnet", PROBE, mode, args.model, args.backend, str(args.device), args.draft],
                           env=env, stdout=data, stderr=log, check=True)
        if mode == "suite":
            save_metadata(out, meta)
            if args.backend == "cuda" and (meta["draft_path"] == "worker") != args.cuda_worker:
                sys.exit("Unexpected CUDA draft path. Rebuild the native backend and CLI with --build.")
        else:
            check_path(out, meta, mode)
    for kind, prompt in PROMPTS.items():
        print(f"Timing {kind} prefill", flush=True)
        with (out / f"{kind}.log").open("wb") as log:
            subprocess.run([CLI, "bench", "-", "--model", args.model, "--backend", args.backend,
                            "--device", str(args.device), "--draft", args.draft, "--profile", "stream",
                            "--batch", "512", "--parallel", "1", "--max", "128", "--runs", "3",
                            "--bench-date", PREFILL_DATE], input=prompt.encode(), env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        check_path(out, meta, kind)


def read_results(out):
    meta = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    backend, index = meta["backend"], meta["device"]
    tag = backend + str(index)
    gpu = meta.get("gpu") or f"Device {index}"
    devices = {tag: (gpu.replace("|", "/"), backend.upper() if backend == "cuda" else "Vulkan")}
    if backend not in ("cuda", "vulkan") or not isinstance(index, int) or index < 0:
        sys.exit("Invalid backend or device in environment.json")
    if (meta["draft_sha256"] != WEIGHTS or meta["config_sha256"] != CONFIG or
            meta["target_manifest_sha256"] != digest(ROOT / "src/Puli/Checkpoint.sha256")):
        sys.exit("Unexpected checkpoint in environment.json")
    if meta["prefill_date"] != PREFILL_DATE or meta["suite_date"] != "2026-12-28":
        sys.exit("Unexpected prompt date in environment.json")
    workload = []
    for mode in ("suite", "parallel"):
        with (out / f"dflash-{mode}-{tag}.jsonl").open() as source:
            for row in map(json.loads, source):
                expected = None if row.get("mode") == "target" else WEIGHTS
                if mode == "suite":
                    workload.append((row["mode"], row["run"], row["name"], row["text"], row["input"]))
                if row["draft_sha256"] != expected or row["device"] != index:
                    sys.exit(f"Unexpected checkpoint or device in {mode}")
    suite = list(report.summarize("suite", devices, out))
    parallel = list(report.summarize("parallel", devices, out))
    log = "\n\n".join(f"{devices[tag][0]} / {backend} / {kind}\n" +
                       (out / f"{kind}.log").read_text(errors="replace").strip() for kind in PROMPTS)
    if log.count(f"{backend.capitalize()} device {index}, ") != 2:
        sys.exit("Wrong prefill device or missing CLI logs")
    timings = list(report.prefill(log, devices))
    return devices[tag], meta, workload, suite, parallel, timings


def summarize(inputs, out):
    devices, suite, parallel, timings = {}, [], [], []
    reference = None
    paths = []
    for i, directory in enumerate(inputs):
        device, meta, workload, singles, bursts, prefill = read_results(directory)
        path = meta["draft_path"]
        if path not in ("native", "worker"):
            sys.exit(f"Invalid draft path in {directory}")
        paths.append(f"{' '.join(device)} ({path})")
        if len(inputs) > 1 and path == "worker":
            device = (f"{device[0]} (worker)", device[1])
            for row in singles + bursts + prefill:
                row["gpu"] = device[0]
        if device in devices.values():
            sys.exit(f"Duplicate GPU, backend and draft path in {directory}")
        if reference is not None and reference != workload:
            sys.exit(f"Prompts or run order differ in {directory}")
        reference = workload
        devices[i] = device
        suite.extend(singles)
        parallel.extend(bursts)
        timings.extend(prefill)
    if out not in inputs:
        out.mkdir(parents=True, exist_ok=False)
        environments = [json.loads((d / "environment.json").read_text(encoding="utf-8")) for d in inputs]
        (out / "environments.json").write_text(json.dumps(environments, indent=2) + "\n", encoding="utf-8")
    for name, rows in (("suite", suite), ("parallel", parallel), ("prefill", timings)):
        (out / f"{name}.csv").write_text(report.as_csv(rows), encoding="utf-8")
    pooled = [r for r in suite if r["task"] == "Pooled" and r["mode"] != "target"]
    def matches(rows, key):
        return f'{sum(int(r["exact"]) for r in rows)}/{sum(int(r[key]) for r in rows)}'
    environment_link = " · [Environment](environment.json)" if out in inputs else " · [Environments](environments.json)"
    doc = ("# DFlash benchmarks\n\n" + ", ".join(paths) + "\n\n"
           f"G64 v1, greedy decoding, linear verification. Rates are in tokens/sec. "
           f"Exact matches against target-only generation were {matches(pooled, 'runs')} for single requests "
           f"and {matches(parallel, 'requests')} for the parallel sweep.\n\n"
           "## DFlash throughput\n\n| replace |\n\n"
           "Single-request generation pools the adaptive suite. The eight-request rate uses the parallel mix. "
           f"[Prefill timings](prefill.csv){environment_link}\n\n"
           "## Parallel DFlash requests\n\n| replace |\n\n"
           "The full sweep including 16 requests is in [parallel.csv](parallel.csv). "
           "Generation can overlap prefill. Use output including prefill for complete bursts.\n\n"
           "## Single-request DFlash generation by prompt\n\n| replace |\n\n"
           "Each pair shows adaptive / wide. [All modes including target only](suite.csv)\n")
    result = report.render(doc, devices, suite, parallel, timings)
    (out / "README.md").write_text(result, encoding="utf-8")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Build the selected native backend and publish the CLI first")
    parser.add_argument("--backend", choices=["cuda", "vulkan"], default="vulkan")
    parser.add_argument("--cuda-worker", action="store_true", help="Use the Python CUDA worker as a comparison")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--model", type=Path, default=os.getenv("PULI_MODEL", str(BASE)))
    parser.add_argument("--draft", type=Path, default=Path(str(BASE) + "-DFlash2-QAT-INT4-G64"))
    parser.add_argument("--out", type=Path, help="New output directory (default is timestamped under artifacts)")
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--compare", type=Path, nargs="+", metavar="DIR", help="Compare completed runs on different GPUs")
    offline.add_argument("--summarize", type=Path, metavar="DIR", help="Only rebuild the report for a completed run")
    args = parser.parse_args()
    if args.cuda_worker and (args.backend != "cuda" or args.compare or args.summarize):
        parser.error("--cuda-worker requires a new CUDA run")
    if args.summarize:
        if args.out or args.build:
            parser.error("--summarize only needs an existing run directory")
        summarize([args.summarize], args.summarize)
        return
    if args.compare and (args.build or len(args.compare) < 2):
        parser.error("--compare needs at least two completed runs and no --build")
    if args.device < 0:
        parser.error("device must be nonnegative")
    tag = "comparison" if args.compare else f"{args.backend}{args.device}"
    out = args.out or ROOT / "artifacts/benchmarks" / f"{tag}-{datetime.now():%Y%m%d-%H%M%S}"
    if out.exists():
        parser.error(f"Output already exists. Choose a new --out directory. {out}")
    print(f"Results and logs in {out}", flush=True)
    if args.compare:
        summarize(args.compare, out)
        return
    try:
        run(args, out)
        summarize([out], out)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"{exc.cmd[0]} failed with exit code {exc.returncode}. Check diagnostics and logs in {out}.")


if __name__ == "__main__":
    main()
