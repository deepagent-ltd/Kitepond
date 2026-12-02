import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "qwen38"
sys.path.insert(0, str(TOOLS))

import run_manifest


class RunManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model_files = []
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "chat_template.jinja"):
            path = self.root / name
            path.write_text(name)
            self.model_files.append(path)
        self.argv = self.root / "argv.json"
        self.argv.write_text(json.dumps({"argv": ["vllm", "serve", "/models/qwen"]}))
        self.spec = self.root / "spec.json"
        self.spec.write_text(json.dumps({
            "run_id": "qwen38-dcp1-off-test",
            "arm": "dcp1-off",
            "service": {"base_url": "http://127.0.0.1:18230", "model": "qwen"},
            "launch": {
                "argv_file": str(self.argv), "gpu_memory_utilization": 0.9,
                "tp": 8, "dp": 1, "ep": 8, "dcp": 1, "mtp": 3, "apc": True, "hisparse": False,
            },
            "model_files": [str(path) for path in self.model_files],
            "planned_cases": ["smoke"],
        }))

    def tearDown(self):
        self.temp.cleanup()

    def init(self):
        return run_manifest.init_run(argparse.Namespace(spec=self.spec, runs_root=self.root / "runs"))

    def release(self):
        path = self.root / "release.json"
        path.write_text(json.dumps({
            "schema": run_manifest.RELEASE_SCHEMA,
            "observed_utc": "2026-12-01T00:00:00+00:00",
            "authorized_and_stopped_by_main": True,
            "all_clients_drained": True,
            "api_running": 0,
            "api_waiting": 0,
            "remaining_qwen_gpu_pids": [],
            "qwen_gpu_memory_bytes_by_uuid": {"GPU-test": 0},
            "active_leases": 0,
            "pending_retirement": 0,
            "host_page_references": 0,
            "expected_idle_pinned_bytes": 0,
            "observed_idle_pinned_bytes": 0,
            "baseline_host_available_bytes": 100,
            "observed_host_available_bytes": 100,
            "host_available_tolerance_bytes": 0,
            "ipc_orphan_paths": [],
            "active_jit_worker_pids": [],
        }))
        return path

    def write_arm_spec(self, arm, tp, dp, ep, dcp, hisparse):
        spec = json.loads(self.spec.read_text())
        spec["run_id"] = f"qwen38-{arm}-test"
        spec["arm"] = arm
        spec["launch"].update({
            "tp": tp, "dp": dp, "ep": ep, "dcp": dcp, "hisparse": hisparse,
        })
        self.spec.write_text(json.dumps(spec))

    def test_arm_whitelist_accepts_only_the_exact_layouts(self):
        layouts = {
            "dcp1-off": (8, 1, 8, 1, False),
            "dcp1-on": (8, 1, 8, 1, True),
            "dcp4-off": (8, 1, 8, 4, False),
            "dcp4-on": (8, 1, 8, 4, True),
            "dcp1-dp2-off": (4, 2, 8, 1, False),
            "dcp1-dp2-on": (4, 2, 8, 1, True),
            "dcp2-dp2-off": (4, 2, 8, 2, False),
            "dcp2-dp2-on": (4, 2, 8, 2, True),
        }
        self.assertEqual(tuple(layouts), run_manifest.ARMS)
        for arm, layout in layouts.items():
            with self.subTest(arm=arm):
                self.write_arm_spec(arm, *layout)
                spec, _ = run_manifest.read_spec(self.spec)
                self.assertEqual(spec["arm"], arm)
                self.assertEqual(
                    tuple(spec["launch"][key] for key in ("tp", "dp", "ep", "dcp", "hisparse")),
                    layout,
                )

    def test_dp2_manifest_initializes_without_service_control(self):
        self.write_arm_spec("dcp2-dp2-on", 4, 2, 8, 2, True)
        run_dir = self.init()
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "INITIALIZED_NO_RESULTS")
        self.assertEqual(manifest["arm"], "dcp2-dp2-on")
        self.assertEqual(
            tuple(manifest["launch"][key] for key in ("tp", "dp", "ep", "dcp")),
            (4, 2, 8, 2),
        )
        self.assertIn("never starts", manifest["service_control"])

    def test_arm_layout_mismatches_and_non_whitelisted_arms_are_rejected(self):
        cases = (
            ("dcp1-dp2-off", (4, 1, 8, 1, False), "TP/DP/EP"),
            ("dcp1-dp2-off", (8, 2, 8, 1, False), "TP/DP/EP"),
            ("dcp1-off", (8, 2, 8, 1, False), "TP/DP/EP"),
            ("dcp4-on", (4, 2, 8, 4, True), "TP/DP/EP"),
            ("dcp2-dp2-off", (4, 2, 8, 8, False), "DCP/HiSparse"),
            ("dcp2-dp2-on", (4, 2, 8, 2, False), "DCP/HiSparse"),
            ("dcp2-off", (8, 1, 8, 2, False), "Unsupported GPU arm"),
            ("dcp4-dp2-off", (4, 2, 8, 4, False), "Unsupported GPU arm"),
            ("dcp8-dp2-off", (4, 2, 8, 8, False), "Unsupported GPU arm"),
        )
        for arm, layout, error in cases:
            with self.subTest(arm=arm, layout=layout):
                self.write_arm_spec(arm, *layout)
                with self.assertRaisesRegex(ValueError, error):
                    run_manifest.read_spec(self.spec)

    def test_seal_is_revisioned_and_verifies_hashes(self):
        run_dir = self.init()
        self.assertTrue((run_dir / "manifest.json").is_file())
        self.assertEqual(
            run_manifest.seal_run(argparse.Namespace(run_dir=run_dir, release=None, require_complete=False)),
            0,
        )
        for name in run_manifest.COMMON_CASE_FILES:
            path = run_dir / "smoke" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("{}" if name.endswith(".json") else name)
        release = self.release()
        self.assertEqual(
            run_manifest.seal_run(argparse.Namespace(run_dir=run_dir, release=release, require_complete=True)),
            0,
        )
        evidence = run_dir / "evidence-manifest-r2.json"
        self.assertTrue(evidence.is_file())
        self.assertEqual(
            run_manifest.verify_run(argparse.Namespace(run_dir=run_dir, evidence=evidence)),
            0,
        )
        (run_dir / "smoke" / "before.prom").write_text("changed")
        self.assertEqual(
            run_manifest.verify_run(argparse.Namespace(run_dir=run_dir, evidence=evidence)),
            2,
        )

    def test_pressure_contract_rejects_collector_only_and_checks_raw_counts(self):
        spec = json.loads(self.spec.read_text())
        spec["planned_cases"] = ["pressure"]
        self.spec.write_text(json.dumps(spec))
        run_dir = self.init()
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["planned_cases"]["pressure"]["required_files"] = [
            "pressure-plan.json", "pressure-metrics/summary.json", "pressure-metrics/metrics-raw.jsonl.gz",
        ]
        manifest_path.write_text(json.dumps(manifest))
        pressure = run_dir / "pressure"
        (pressure / "pressure-metrics").mkdir(parents=True)
        (pressure / "pressure-plan.json").write_text("{}")
        (pressure / "pressure-metrics" / "summary.json").write_text("{}")
        (pressure / "pressure-metrics" / "metrics-raw.jsonl.gz").write_bytes(b"collector")
        self.assertEqual(
            run_manifest.seal_run(argparse.Namespace(run_dir=run_dir, release=None, require_complete=False)),
            0,
        )
        old = json.loads((run_dir / "evidence-manifest-r1.json").read_text())
        self.assertEqual(old["case_evidence"]["pressure"]["status"], "INCOMPLETE")
        self.assertIn("summary.json", old["case_evidence"]["pressure"]["missing_files"])

        for name in run_manifest.CASE_FILES["pressure"]:
            path = pressure / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == "input-manifest.json":
                path.write_text(json.dumps({"requests": [{}, {}, {}, {}]}))
            elif name == "summary.json":
                path.write_text(json.dumps({"status": "PASS_PRESSURE"}))
            elif name.endswith(".json"):
                path.write_text("{}")
            else:
                path.write_bytes(name.encode())
        (pressure / "requests").mkdir(exist_ok=True)
        (pressure / "events").mkdir(exist_ok=True)
        for ordinal, phase in enumerate(("cold", "fill", "revisit", "probe")):
            (pressure / "requests" / f"{phase}-{ordinal:04d}.json.gz").write_bytes(b"body")
            (pressure / "events" / f"{phase}-{ordinal:04d}.jsonl.gz").write_bytes(b"sse")
        self.assertEqual(
            run_manifest.seal_run(argparse.Namespace(
                run_dir=run_dir, release=self.release(), require_complete=True,
            )),
            0,
        )
        complete = json.loads((run_dir / "evidence-manifest-r2.json").read_text())
        self.assertEqual(complete["case_evidence"]["pressure"]["status"], "FILES_PRESENT")
        self.assertEqual(complete["case_evidence"]["pressure"]["matched_globs"], {
            "requests/*.json.gz": 4,
            "events/*.jsonl.gz": 4,
        })
        (pressure / "events" / "probe-0003.jsonl.gz").unlink()
        self.assertEqual(
            run_manifest.seal_run(argparse.Namespace(run_dir=run_dir, release=None, require_complete=False)),
            0,
        )
        incomplete = json.loads((run_dir / "evidence-manifest-r3.json").read_text())
        self.assertEqual(incomplete["case_evidence"]["pressure"]["status"], "INCOMPLETE")
        self.assertIn(
            "events/*.jsonl.gz:expected_4_found_3",
            incomplete["case_evidence"]["pressure"]["missing_files"],
        )

    def test_null_release_is_not_pass_and_secrets_are_rejected(self):
        template = self.root / "release-template.json"
        run_manifest.release_template(argparse.Namespace(output=template))
        _, errors = run_manifest.validate_release(template)
        self.assertIn("authorized_and_stopped_by_main", errors)
        self.assertIn("qwen_gpu_memory_bytes_by_uuid", errors)
        spec = json.loads(self.spec.read_text())
        spec["service"]["api_key"] = "not-accepted"
        self.spec.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "Sensitive field"):
            self.init()


if __name__ == "__main__":
    unittest.main()
