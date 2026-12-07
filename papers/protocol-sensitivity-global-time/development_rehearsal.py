"""Recheck the January 2021 development audit before any rehearsal fit."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter

from src.baseline_data import digest

from development_diagnostics import diagnose_cell
from release_inputs import read_bounded_cells
from run_development_candidate_screen import _sha256, _write_json


SCOPE = "foundationalassist-development-rehearsal-parity"
WINDOW = ("2021-01-01", "2021-02-01")
UNIT = "node_code"
THRESHOLDS = {"min_seen": 1, "min_candidates": 40}
ARMS = ("calendar", "role_bounded")
COUNT_FIELDS = (
    "reference", "without_anchor", "ineligible_at_cutoff", "threshold_failures", "cohort",
    "targets", "no_target", "any_cold", "all_cold", "mixed", "evaluable",
    "target_unit_occurrences", "cold_target_unit_occurrences",
    "graph_learners", "graph_events", "graph_edges", "graph_units",
)
CODE_FILES = (
    "development_rehearsal.py", "release_inputs.py", "run_development_candidate_screen.py",
    "development_diagnostics.py", "evaluation_checks.py", "../../src/baseline_data.py",
)


def rehearsal_source_identity():
    paper = Path(__file__).resolve().parent
    repository = paper.parent.parent
    revision = check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    return revision, {name: _sha256(paper / name) for name in CODE_FILES}


def _pinned_json(path, expected, label):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"{label} checksum mismatch")
    return json.loads(payload)


def _prior_audit_cells(audit):
    matching = [
        row["cells"] for row in audit["cells"]
        if row["window"]["start"] == f"{WINDOW[0]}T00:00:00+00:00"
        and row["window"]["end"] == f"{WINDOW[1]}T00:00:00+00:00"
        and all(row["window"][key] == value for key, value in THRESHOLDS.items())
    ]
    if len(matching) != 1:
        raise ValueError("Require exactly one matching cell from the pinned development audit")
    return matching[0]


def run_development_parity(data_directory, output_directory, *, plan, approval, audit, audit_ledger):
    """Record authorization, replay the bounded development cell, and compare counts."""
    if approval.get("scope") != SCOPE or approval.get("approved_plan_sha256") != digest(plan):
        raise PermissionError("Require separate approval of the development parity plan")
    reference = approval.get("authorization_reference")
    if not isinstance(reference, str) or not reference.strip():
        raise PermissionError("Require a recorded development rehearsal authorization")
    revision, code_hashes = rehearsal_source_identity()
    if plan.get("candidate_commit") != revision or plan.get("code_sha256") != code_hashes:
        raise ValueError("Candidate freeze commit or rehearsal code hashes differ")

    prior = _prior_audit_cells(_pinned_json(audit, plan.get("audit_sha256"), "Prior audit"))
    prior_access = _pinned_json(audit_ledger, plan.get("audit_ledger_sha256"), "Prior audit ledger")
    source_hashes = plan.get("source_sha256")
    if source_hashes != prior_access.get("source_sha256") or not isinstance(source_hashes, dict):
        raise ValueError("Require the same source checksums as the pinned development audit")
    for arm in ARMS:
        if any(field not in prior[f"{UNIT}:{arm}"] for field in COUNT_FIELDS):
            raise ValueError("The prior audit is missing a required count")
    window = dict(start_utc=WINDOW[0], exclusive_end_utc=WINDOW[1], horizon_days=31)
    output_directory.mkdir(exist_ok=False)
    ledger = output_directory / "access-ledger.json"
    _write_json(ledger, {
        "scope": SCOPE, "authorization_reference": reference,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "approved_plan_sha256": digest(plan), "plan": plan,
        "window": window, "unit": UNIT, "thresholds": THRESHOLDS,
        "purpose": "development parity verification only",
        "access_policy": "Verify and parse the CSVs; exclude events at or after the cell end before mapping.",
    })

    start_time = perf_counter()
    cells, _ = read_bounded_cells(data_directory, source_hashes, [window])
    mapping_seconds = perf_counter() - start_time
    cell = cells[31]
    start_time = perf_counter()
    replay = diagnose_cell(cell.rows, cell.start_utc, cell.exclusive_end_utc, **THRESHOLDS)["cells"]
    diagnostics_seconds = perf_counter() - start_time
    mismatches = {
        arm: [field for field in COUNT_FIELDS if replay[f"{UNIT}:{arm}"][field] != prior[f"{UNIT}:{arm}"][field]]
        for arm in ARMS
    }
    matched = not any(mismatches.values())
    report = output_directory / "parity-receipt.json"
    _write_json(report, {
        "scope": SCOPE, "status": "matched" if matched else "mismatch",
        "access_ledger_sha256": _sha256(ledger),
        "audit_sha256": plan["audit_sha256"],
        "compared_fields": list(COUNT_FIELDS), "mismatch_fields_by_protocol": mismatches,
        "mapping_seconds": mapping_seconds, "diagnostics_seconds": diagnostics_seconds,
    })
    if not matched:
        raise ValueError("Development parity mismatch; inspect the internal parity receipt")
    return report
