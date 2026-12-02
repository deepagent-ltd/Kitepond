#!/usr/bin/env python3
"""Initialize and seal Qwen acceptance run directories without service control."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

SCHEMA = "kitepond.qwen38-run-manifest.v1"
EVIDENCE_SCHEMA = "kitepond.qwen38-evidence-manifest.v1"
RELEASE_SCHEMA = "kitepond.qwen38-release-check.v1"
ARMS = (
    "dcp1-off", "dcp1-on", "dcp4-off", "dcp4-on",
    "dcp1-dp2-off", "dcp1-dp2-on", "dcp2-dp2-off", "dcp2-dp2-on",
)
DP2_ARMS = frozenset(arm for arm in ARMS if "-dp2-" in arm)
CASES = (
    "accuracy", "page-boundary", "smoke", "prefill", "decode", "apc", "agent",
    "pressure", "soak",
)
SENSITIVE_KEYS = {
    "api_key", "api_key_file", "authorization", "password", "secret", "secrets",
    "credential", "credentials", "headers", "env", "environment",
}
SENSITIVE_ARGV = {
    "--api-key", "--api-key-file", "--hf-token", "--huggingface-token", "--authorization",
}
COMMON_CASE_FILES = (
    "plan.json", "summary.json", "requests.jsonl", "metrics-samples.jsonl",
    "metrics-raw.jsonl.gz", "before.prom", "after.prom",
)
CASE_FILES = {
    **{
        name: COMMON_CASE_FILES
        for name in ("accuracy", "page-boundary", "smoke", "prefill", "decode", "apc")
    },
    "agent": (
        "plan.json", "summary.json", "metrics-samples.jsonl", "metrics-raw.jsonl.gz",
        "before.prom", "after.prom", "replay/summary.json", "replay/requests.jsonl",
    ),
    "pressure": (
        "pressure-plan.json", "capacity-evidence.json", "plan.json", "input-manifest.json", "summary.json",
        "requests.jsonl", "metrics-samples.jsonl", "metrics-raw.jsonl.gz",
        "before.prom", "after.prom",
        "cold-before.prom", "cold-after.prom",
        "fill-before.prom", "fill-after.prom",
        "revisit-before.prom", "revisit-after.prom",
        "probe-before.prom", "probe-after.prom",
    ),
    "soak": ("soak-plan.json", "soak-summary.json", "soak-metrics/summary.json", "soak-metrics/metrics-raw.jsonl.gz"),
}
CASE_GLOBS = {"pressure": ("requests/*.json.gz", "events/*.jsonl.gz")}
SPEC_KEYS = {
    "run_id", "arm", "service", "launch", "model_files", "dataset_files",
    "planned_cases", "capacity_report", "notes",
}
SERVICE_KEYS = {"base_url", "model"}
LAUNCH_KEYS = {
    "argv_file", "image_digest", "vllm_commit", "wheel_sha256", "python_version",
    "torch_version", "cuda_version", "nccl_version", "gpu_memory_utilization",
    "tp", "dp", "ep", "dcp", "mtp", "apc", "hisparse", "block_tokens",
    "host_pool_gib", "compilation_config", "max_num_seqs", "max_num_batched_tokens",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path: Path, value):
    with path.open("xb") as target:
        target.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def file_ref(path: Path):
    path = path.resolve(strict=True)
    sensitive_names = {".env", "id_rsa", "id_ed25519", "credentials", "credentials.json", "secrets.json", "api_key", "api_key.txt"}
    if path.name.lower() in sensitive_names or path.suffix.lower() in (".key", ".pem", ".p12", ".pfx"):
        raise ValueError("Credential and private-key files are not accepted as evidence inputs")
    if not path.is_file():
        raise ValueError(f"Not a regular evidence input: {path}")
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def reject_sensitive(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in SENSITIVE_KEYS:
                raise ValueError(f"Sensitive field is not accepted in a run manifest: {key}")
            reject_sensitive(item)
    elif isinstance(value, list):
        for item in value:
            reject_sensitive(item)


def read_spec(path: Path):
    reject_sensitive(json.loads(path.read_bytes()))
    spec = json.loads(path.read_bytes())
    if not isinstance(spec, dict) or set(spec) - SPEC_KEYS:
        raise ValueError("Run spec has unknown fields")
    required = {"run_id", "arm", "service", "launch", "model_files", "planned_cases"}
    if not required <= spec.keys():
        raise ValueError("Run spec is incomplete")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", spec["run_id"]):
        raise ValueError("Unsafe run ID")
    if spec["arm"] not in ARMS:
        raise ValueError("Unsupported GPU arm")
    service = spec["service"]
    if not isinstance(service, dict) or set(service) != SERVICE_KEYS:
        raise ValueError("Service must contain only base_url and model")
    launch = spec["launch"]
    if not isinstance(launch, dict) or set(launch) - LAUNCH_KEYS or "argv_file" not in launch:
        raise ValueError("Launch fields are invalid")
    for key in ("tp", "dp", "ep", "dcp", "mtp"):
        if key in launch and (type(launch[key]) is not int or launch[key] <= 0):
            raise ValueError(f"Invalid launch {key}")
    expected_dcp = int(spec["arm"][3])
    if launch.get("dcp") != expected_dcp or launch.get("hisparse") is not (spec["arm"].endswith("-on")):
        raise ValueError("Arm and launch DCP/HiSparse fields disagree")
    expected_topology = (4, 2, 8) if spec["arm"] in DP2_ARMS else (8, 1, 8)
    actual_topology = tuple(launch.get(key) for key in ("tp", "dp", "ep"))
    if actual_topology != expected_topology:
        raise ValueError(
            f"Arm and launch TP/DP/EP fields disagree; expected {expected_topology}"
        )
    if launch.get("gpu_memory_utilization") != 0.90:
        raise ValueError("Acceptance GPU memory utilization must be fixed at 0.90")
    argv_doc = json.loads(Path(launch["argv_file"]).read_bytes())
    argv = argv_doc.get("argv") if isinstance(argv_doc, dict) else argv_doc
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(item, str) for item in argv)
        or any(item in SENSITIVE_ARGV or item.startswith(("--api-key=", "--hf-token=")) for item in argv)
    ):
        raise ValueError("Launch argv is invalid or contains a credential flag")
    cases = spec["planned_cases"]
    if (
        not isinstance(cases, list)
        or not cases
        or len(set(cases)) != len(cases)
        or any(case not in CASES for case in cases)
    ):
        raise ValueError("Invalid planned cases")
    if not isinstance(spec["model_files"], list) or len(spec["model_files"]) < 4:
        raise ValueError("Model config, index, tokenizer and template files are required")
    names = {Path(name).name for name in spec["model_files"]}
    if not {"config.json", "model.safetensors.index.json", "tokenizer.json", "chat_template.jinja"} <= names:
        raise ValueError("Model fingerprint files are incomplete")
    return spec, argv


def source_identity():
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    tools = {}
    for path in sorted((root / "tools" / "qwen38").glob("*.py")):
        tools[path.name] = sha256_file(path)
    return {"repository": str(root), "commit": commit, "dirty_at_init": dirty, "tool_sha256": tools}


def init_run(args):
    spec, argv = read_spec(args.spec)
    run_dir = args.runs_root.resolve() / spec["run_id"]
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("logs", "capacity", "checklists"):
        (run_dir / name).mkdir()
    manifest = {
        "schema": SCHEMA,
        "status": "INITIALIZED_NO_RESULTS",
        "created_utc": utc_now(),
        "run_id": spec["run_id"],
        "arm": spec["arm"],
        "service": spec["service"],
        "source": source_identity(),
        "run_spec_sha256": sha256_file(args.spec),
        "launch": {key: value for key, value in spec["launch"].items() if key != "argv_file"},
        "launch_argv": argv,
        "launch_argv_ref": file_ref(Path(spec["launch"]["argv_file"])),
        "model_files": [file_ref(Path(name)) for name in spec["model_files"]],
        "dataset_files": [file_ref(Path(name)) for name in spec.get("dataset_files", [])],
        "capacity_report_ref": file_ref(Path(spec["capacity_report"])) if spec.get("capacity_report") else None,
        "planned_cases": {
            case: {
                "status": "PLANNED",
                "required_files": list(CASE_FILES[case]),
                "required_globs": list(CASE_GLOBS.get(case, ())),
            }
            for case in spec["planned_cases"]
        },
        "notes": spec.get("notes"),
        "service_control": "External main thread only; this tool never starts, stops, restores or schedules GPU work.",
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "checklists" / "evidence.json", {
        "schema": "kitepond.qwen38-evidence-checklist.v1",
        "startup": [
            "manifest launch argv, image/wheel/source identity and 0.90 GPU utilization are fixed",
            "model config/index/tokenizer/template and dataset hashes match the intended artifacts",
            "startup logs prove actual QSA FP8 backend, DCP groups, MTP3, APC, HiSparse and graph coverage; configuration flags alone are insufficient",
            "before.prom shows zero running/waiting and the short smoke response is checked before long cases",
        ],
        "per_case": "Required raw request/SSE/metrics, summary and sampling-window evidence is enumerated in manifest.planned_cases.",
        "capacity": "Separate logical tokens, per-rank and whole-machine physical bytes, per-DP and tightest-rank limits; record actual admission rather than deriving success from pool size.",
        "reuse": "A case is skipped only when the same launch/process identity, immutable input hashes and complete prior receipt are bound into this run directory.",
        "release": "Drain clients; main stops only its Qwen processes; verify GPU PID/memory, leases/pins/pages, host RAM, IPC and JIT workers before restore.",
    })
    print(json.dumps({"status": manifest["status"], "run_dir": str(run_dir)}, indent=2))
    return run_dir


def release_template(args):
    value = {
        "schema": RELEASE_SCHEMA,
        "observed_utc": None,
        "authorized_and_stopped_by_main": None,
        "all_clients_drained": None,
        "api_running": None,
        "api_waiting": None,
        "remaining_qwen_gpu_pids": None,
        "qwen_gpu_memory_bytes_by_uuid": None,
        "active_leases": None,
        "pending_retirement": None,
        "host_page_references": None,
        "expected_idle_pinned_bytes": None,
        "observed_idle_pinned_bytes": None,
        "baseline_host_available_bytes": None,
        "observed_host_available_bytes": None,
        "host_available_tolerance_bytes": None,
        "ipc_orphan_paths": None,
        "active_jit_worker_pids": None,
        "notes": "Fill only from read-only observations after the main thread drains and stops Qwen; null is not pass.",
    }
    write_json(args.output, value)


def validate_release(path: Path):
    value = json.loads(path.read_bytes())
    errors = []
    if value.get("schema") != RELEASE_SCHEMA:
        raise ValueError("Unsupported release check schema")
    for key in ("authorized_and_stopped_by_main", "all_clients_drained"):
        if value.get(key) is not True:
            errors.append(key)
    for key in (
        "api_running", "api_waiting", "active_leases", "pending_retirement", "host_page_references",
        "expected_idle_pinned_bytes", "observed_idle_pinned_bytes",
    ):
        if value.get(key) != 0 and key not in ("expected_idle_pinned_bytes",):
            errors.append(key)
    for key in ("remaining_qwen_gpu_pids", "ipc_orphan_paths", "active_jit_worker_pids"):
        if value.get(key) != []:
            errors.append(key)
    devices = value.get("qwen_gpu_memory_bytes_by_uuid")
    if not isinstance(devices, dict) or not devices or any(
        not name.startswith("GPU-") or type(used) is not int or used != 0
        for name, used in devices.items()
    ):
        errors.append("qwen_gpu_memory_bytes_by_uuid")
    if value.get("expected_idle_pinned_bytes") != value.get("observed_idle_pinned_bytes"):
        errors.append("pinned_not_returned_to_idle")
    baseline = value.get("baseline_host_available_bytes")
    current = value.get("observed_host_available_bytes")
    tolerance = value.get("host_available_tolerance_bytes")
    if any(type(item) is not int or item < 0 for item in (baseline, current, tolerance)):
        errors.append("host_available_counters")
    elif current + tolerance < baseline:
        errors.append("host_available_not_restored")
    if not isinstance(value.get("observed_utc"), str) or not value["observed_utc"]:
        errors.append("observed_utc")
    return value, sorted(set(errors))


def inventory(run_dir: Path):
    rows = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative == "manifest.json" or relative.startswith("evidence-manifest-r") or relative.startswith("closeout-r") or relative.startswith("SHA256SUMS-r"):
            continue
        rows.append({"path": relative, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return rows


def seal_run(args):
    run_dir = args.run_dir.resolve(strict=True)
    manifest = json.loads((run_dir / "manifest.json").read_bytes())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported run manifest")
    revisions = [int(path.stem.removeprefix("evidence-manifest-r")) for path in run_dir.glob("evidence-manifest-r*.json")]
    revision = max(revisions, default=0) + 1
    cases = {}
    for case, contract in manifest["planned_cases"].items():
        case_root = run_dir / case
        required = CASE_FILES[case] if case == "pressure" else contract["required_files"]
        required_globs = CASE_GLOBS.get(case, ())
        missing = [name for name in required if not (case_root / name).is_file()]
        matched_globs = {}
        for pattern in required_globs:
            matches = [path for path in case_root.glob(pattern) if path.is_file()]
            matched_globs[pattern] = len(matches)
            if not matches:
                missing.append(pattern)
        if case == "pressure" and (case_root / "input-manifest.json").is_file():
            document = json.loads((case_root / "input-manifest.json").read_bytes())
            requests = document.get("requests")
            if not isinstance(requests, list) or not requests:
                missing.append("input-manifest.json:invalid_request_ledger")
            else:
                for pattern, count in matched_globs.items():
                    if count != len(requests):
                        missing.append(f"{pattern}:expected_{len(requests)}_found_{count}")
        summary_path = case_root / "summary.json"
        observed_status = None
        if summary_path.is_file():
            summary = json.loads(summary_path.read_bytes())
            observed_status = summary.get("status")
        cases[case] = {
            "status": "FILES_PRESENT" if not missing else "INCOMPLETE",
            "reported_status": observed_status,
            "missing_files": missing,
            "matched_globs": matched_globs,
        }
    release = None
    if args.release:
        release, errors = validate_release(args.release)
        release = {"ref": file_ref(args.release), "errors": errors, "passed": not errors}
    complete = (
        all(case["status"] == "FILES_PRESENT" for case in cases.values())
        and release is not None and release["passed"]
    )
    files = inventory(run_dir)
    evidence = {
        "schema": EVIDENCE_SCHEMA,
        "revision": revision,
        "created_utc": utc_now(),
        "run_id": manifest["run_id"],
        "arm": manifest["arm"],
        "run_manifest_sha256": sha256_file(run_dir / "manifest.json"),
        "run_directory": str(run_dir),
        "case_evidence": cases,
        "release_check": release,
        "files": files,
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "result_claim": "File completeness and release validation only; read each case summary for performance, correctness or pressure qualification.",
    }
    evidence_path = run_dir / f"evidence-manifest-r{revision}.json"
    write_json(evidence_path, evidence)
    lines = [f"{row['sha256']}  {row['path']}" for row in files]
    lines.append(f"{sha256_file(run_dir / 'manifest.json')}  manifest.json")
    lines.append(f"{sha256_file(evidence_path)}  {evidence_path.name}")
    (run_dir / f"SHA256SUMS-r{revision}").write_text("\n".join(lines) + "\n")
    write_json(run_dir / f"closeout-r{revision}.json", {
        "status": evidence["status"],
        "evidence_manifest": evidence_path.name,
        "sha256sums": f"SHA256SUMS-r{revision}",
        "release_evidence_included": release is not None,
    })
    print(json.dumps({
        "status": evidence["status"], "revision": revision,
        "cases": cases, "release": release,
        "evidence": str(evidence_path),
    }, indent=2))
    if args.require_complete and not complete:
        return 2
    return 0


def verify_run(args):
    run_dir = args.run_dir.resolve(strict=True)
    evidence_path = args.evidence.resolve(strict=True)
    evidence = json.loads(evidence_path.read_bytes())
    if evidence.get("schema") != EVIDENCE_SCHEMA or evidence.get("run_directory") != str(run_dir):
        raise ValueError("Evidence manifest does not belong to this run directory")
    if sha256_file(run_dir / "manifest.json") != evidence["run_manifest_sha256"]:
        raise ValueError("Initial run manifest hash changed")
    errors = []
    for row in evidence["files"]:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Evidence manifest contains an unsafe path")
        path = (run_dir / relative).resolve()
        if not path.is_relative_to(run_dir):
            raise ValueError("Evidence manifest path escapes the run directory")
        if not path.is_file() or sha256_file(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            errors.append(row["path"])
    result = {
        "status": "HASHES_MATCH" if not errors else "HASH_MISMATCH",
        "revision": evidence["revision"],
        "checked_files": len(evidence["files"]),
        "errors": errors,
        "release_qualification": evidence["result_claim"],
    }
    print(json.dumps(result, indent=2))
    return 0 if not errors else 2


def parser():
    value = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = value.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--spec", type=Path, required=True)
    init.add_argument("--runs-root", type=Path, required=True)
    init.set_defaults(handler=init_run)
    release = sub.add_parser("release-template")
    release.add_argument("--output", type=Path, required=True)
    release.set_defaults(handler=lambda args: (release_template(args), 0)[1])
    seal = sub.add_parser("seal")
    seal.add_argument("--run-dir", type=Path, required=True)
    seal.add_argument("--release", type=Path)
    seal.add_argument("--require-complete", action="store_true")
    seal.set_defaults(handler=seal_run)
    verify = sub.add_parser("verify")
    verify.add_argument("--run-dir", type=Path, required=True)
    verify.add_argument("--evidence", type=Path, required=True)
    verify.set_defaults(handler=verify_run)
    return value


def main():
    args = parser().parse_args()
    result = args.handler(args)
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
