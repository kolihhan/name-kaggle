import json
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ReviewCommand(unittest.TestCase):
    def test_synthetic_review_stop_and_overlap(self):
        script = Path(__file__).resolve().parents[1] / "scripts/ntl_research_review.py"
        sys.path.insert(0, str(script.parent))
        from ntl_research_review import LABELS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def save(name, obj):
                path = root / name
                path.write_text(json.dumps(obj))
                return hashlib.sha256(path.read_bytes()).hexdigest()

            labels = sorted(LABELS)
            panel = [dict(id=str(i), prompt="test", source="test", label=label)
                     for i, label in enumerate(labels)]
            prereg = dict.fromkeys(("hypothesis", "intervention", "spec_attestation",
                                    "rights_attestation", "exposure_attestation", "budget_attestation",
                                    "prereg_record", "review_record", "mde_basis", "conditions"),
                                   "synthetic fixture")
            prereg.update(panel="panel.json", panel_sha256=save("panel.json", panel),
                          panel_kind="independent", stage="full", gpu_seconds=0, cpu_seconds=20,
                          baseline="a"*64, candidate="b"*64, baseline_repeats=10,
                          minimum_delta=.02, expected_delta=.10, mde=.01,
                          frozen_at="2026-01-01T00:00:00Z",
                          exposure={arm: dict(prompt=["fit"], source=["fit"])
                                    for arm in ("baseline", "candidate")})
            runs = []
            for i in range(11):
                name = f"rows{i}.json"
                rows = [dict(row, prediction=row["label"] if i == 10 else labels[0]) for row in panel]
                runs.append(dict(run_id=str(i), execution_record=f"fixture-{i}", mode="fresh",
                                 build=prereg["candidate" if i == 10 else "baseline"],
                                 conditions=prereg["conditions"], predictions=name,
                                 sha256=save(name, rows), cpu_seconds=1, gpu_seconds=0,
                                 started_at=f"2026-01-01T00:00:{2*i+1:02d}Z",
                                 ended_at=f"2026-01-01T00:00:{2*i+2:02d}Z"))

            def invoke():
                digest = save("prereg.json", prereg)
                save("evidence.json", dict(prereg_sha256=digest, runs=runs))
                return subprocess.run([sys.executable, str(script), "--prereg", str(root/"prereg.json"),
                                       "--sha256", digest, "--evidence", str(root/"evidence.json")],
                                      capture_output=True, text=True)

            run = invoke()
            self.assertEqual(run.returncode, 0, run.stdout)
            self.assertAlmostEqual(json.loads(run.stdout)["candidate_ba"], 1)
            candidate = runs.pop()
            self.assertIn("at least ten", json.loads(invoke().stdout)["reason"])
            runs.append(candidate)
            runs[-1].update(predictions="wrong.json", sha256=save("wrong.json", rows[::-1]))
            self.assertIn("ordering differ", json.loads(invoke().stdout)["reason"])
            runs[-1].update(predictions=runs[0]["predictions"], sha256=runs[0]["sha256"])
            self.assertEqual(json.loads(invoke().stdout)["disposition"], "STOP")
            prereg["exposure"]["baseline"]["prompt"] = ["test"]
            self.assertEqual(json.loads(invoke().stdout)["disposition"], "BLOCKED")

    def test_current_missing_evidence_blocks(self):
        script = Path(__file__).resolve().parents[1] / "scripts/ntl_research_review.py"
        run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertEqual(json.loads(run.stdout)["disposition"], "BLOCKED")
