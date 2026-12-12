"""Review one local, preregistered NTL comparison without running inference.

Run python scripts/ntl_research_review.py --prereg PLAN.json --sha256 DIGEST
    --evidence RUNS.json

Record the plan digest in a dated external record before execution and pass that
digest at review. The plan names one hypothesis/intervention, build digests,
shared conditions, total CPU budget, A repeat count, expected/minimum BA gain
and MDE with assumptions. It links spec, rights, exposure and budget attestations.
Freeze at least ten A executions to estimate same-condition repeatability.

The plan pins a local JSON array of {id, prompt, source, label} and lists each
arm's prior prompt/source exposure. Evidence references the plan digest and
contains ordered run records. Each links to fresh execution evidence and a
hashed JSON prediction array of {id, label, prediction}. The CLI tests show
the exact keys using synthetic data only.

The reviewer checks consistency against supplied records. Reviewers still
verify the external freeze timestamp, fresh-execution receipts and attestations.
REVIEW on a subset means review before full evaluation. On full evaluation it
means review the evidence. This command never launches or authorizes a run.
"""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re


LABELS = set("""
gpt-5.5 gpt-5.6-luna gpt-5.6-sol gpt-5.6-terra gpt-6-astra
gemini-3.1-pro-preview gemini-3.6-flash gemini-3.7-flash gemini-3.8-flash
claude-fable-5 claude-opus-4-6 claude-opus-4-8 claude-opus-5 claude-sonnet-5
qwen3.8-max glm-5.3 glm-5.3-flash kimi-k3
""".split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() is not None, "Timestamps must include timezone")
    return parsed


def review(prereg_path, digest, evidence_path):
    require(fingerprint(prereg_path) == digest, "Preregistration digest differs")
    prereg = json.loads(prereg_path.read_text())
    evidence = json.loads(evidence_path.read_text())
    require(evidence["prereg_sha256"] == digest, "Evidence references another preregistration")
    for key in ("hypothesis", "intervention", "spec_attestation", "rights_attestation",
                "exposure_attestation", "budget_attestation", "prereg_record"):
        require(isinstance(prereg[key], str) and prereg[key].strip(), f"Missing {key}")
    require(prereg["panel_kind"] == "independent", "Independent panel required")
    require(bool(prereg["review_record"].strip()), "Missing independent integrity review record")
    require(prereg["stage"] in ("screen", "full"), "Invalid evaluation stage")
    require(prereg["stage"] != "screen" or prereg.get("screen_authorized") is True,
            "Subset screen lacks authorization")
    require(prereg["gpu_seconds"] == 0 and prereg["cpu_seconds"] > 0, "CPU-only budget required")
    require(0 < prereg["minimum_delta"] <= 1, "Invalid minimum BA gain")
    require(prereg["expected_delta"] >= prereg["minimum_delta"] >= prereg["mde"] > 0,
            "Expected gain and threshold must cover the preregistered MDE")
    require(bool(prereg["mde_basis"].strip()), "Missing MDE assumptions")
    require(prereg["baseline"] != prereg["candidate"], "Distinct builds required")
    for name in ("baseline", "candidate"):
        require(re.fullmatch(r"[0-9a-f]{64}", prereg[name]), f"Unpinned {name} build")
    panel_path = prereg_path.parent / prereg["panel"]
    require(fingerprint(panel_path) == prereg["panel_sha256"], "Panel digest differs")
    panel = json.loads(panel_path.read_text())
    ids = [row["id"] for row in panel]
    truth = [row["label"] for row in panel]
    require(all(ids) and len(set(ids)) == len(ids) and set(truth) == LABELS,
            "Expected unique row IDs and all 18 official labels")
    for field in ("prompt", "source"):
        groups = {row[field] for row in panel}
        for arm in ("baseline", "candidate"):
            prior = prereg["exposure"][arm][field]
            require(all(groups) and isinstance(prior, list) and all(prior)
                    and not groups.intersection(prior), f"{arm} {field} overlap or invalid keys")

    counts = Counter(truth)
    runs = evidence["runs"]
    repeats = prereg["baseline_repeats"]
    require(type(repeats) is int and repeats >= 10 and len(runs) == repeats + 1,
            "Need at least ten preregistered A executions followed by one B execution")
    scores, run_ids, receipts = [], set(), set()
    last_end = timestamp(prereg["frozen_at"])
    elapsed = 0
    for index, run in enumerate(runs):
        arm = "baseline" if index < repeats else "candidate"
        start, end = timestamp(run["started_at"]), timestamp(run["ended_at"])
        require(last_end <= start < end, "Runs must follow preregistration and execute in order")
        last_end = end
        require(run["run_id"] and run["run_id"] not in run_ids and run["execution_record"]
                and run["execution_record"] not in receipts
                and run["mode"] == "fresh" and run["gpu_seconds"] == 0,
                "Distinct fresh CPU executions and run records required")
        run_ids.add(run["run_id"])
        receipts.add(run["execution_record"])
        require(run["build"] == prereg[arm] and run["conditions"] == prereg["conditions"]
                and bool(run["conditions"]), "Build or conditions differ")
        require(0 < run["cpu_seconds"] <= prereg["cpu_seconds"], "CPU budget exceeded")
        elapsed += run["cpu_seconds"]
        predictions = evidence_path.parent / run["predictions"]
        require(fingerprint(predictions) == run["sha256"], "Prediction digest differs")
        rows = json.loads(predictions.read_text())
        require([(row["id"], row["label"]) for row in rows] == list(zip(ids, truth)),
                "Run row IDs, labels or ordering differ")
        require(all(row["prediction"] in LABELS for row in rows), "Invalid prediction label")
        scores.append(sum((row["prediction"] == label) / counts[label]
                          for row, label in zip(rows, truth)) / 18)
    require(elapsed <= prereg["cpu_seconds"], "Total CPU budget exceeded")
    noise = max(scores[:-1]) - min(scores[:-1])
    delta = scores[-1] - scores[0]
    return dict(disposition="REVIEW" if delta >= prereg["minimum_delta"] and delta > noise else "STOP",
                stage=prereg["stage"], rows=len(ids), baseline_ba=scores[:-1],
                candidate_ba=scores[-1], delta=delta, aa_spread=noise, cpu_seconds=elapsed,
                implementation=prereg["candidate"], evidence=str(evidence_path),
                runs=[run["execution_record"] for run in runs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prereg", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    try:
        require(all((args.prereg, args.sha256, args.evidence)),
                "Missing frozen preregistration, independent full18 panel and fresh A/A then A/B evidence")
        result = review(args.prereg, args.sha256, args.evidence)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        result = dict(disposition="BLOCKED", reason=str(error))
    print(json.dumps(result))
    return {"BLOCKED": 2, "STOP": 1, "REVIEW": 0}[result["disposition"]]


if __name__ == "__main__":
    raise SystemExit(main())
