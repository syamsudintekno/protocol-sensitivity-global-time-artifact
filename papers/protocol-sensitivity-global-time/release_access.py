"""Pre-access validation for the scheduled FoundationalASSIST roles.

This module checks metadata and writes a ledger. Source release I/O belongs to
a role-specific runner that calls this gate before opening any source inputs.
"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import re

from src.baseline_data import digest

from run_development_candidate_screen import INTERACTIONS, SKILLS, _sha256, _write_json


SCHEDULE_STARTS = {"validation": "2021-02-01", "final": "2021-03-08"}
ALLOWED_HORIZONS = {7, 31}


def _checksum(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def validate_pre_access(*, plan, approval, freeze_receipt, validation_selection=None):
    """Check one role's metadata without opening the source release."""
    role = plan.get("role")
    if role not in SCHEDULE_STARTS or approval.get("scope") != f"foundationalassist-{role}":
        raise PermissionError("Require separate approval for the requested role")
    reference = approval.get("authorization_reference")
    if not isinstance(reference, str) or not reference.strip():
        raise PermissionError("Require a recorded authorization reference")
    plan_hash = digest(plan)
    if approval.get("approved_plan_sha256") != plan_hash:
        raise PermissionError("Requested plan differs from the approved plan")

    start = plan.get("start_utc")
    horizons = plan.get("horizons_days")
    if start != SCHEDULE_STARTS[role] or (
        not isinstance(horizons, list) or not horizons
        or any(type(days) is not int or days not in ALLOWED_HORIZONS for days in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValueError("Requested dates or horizons fall outside the scheduled role")
    release = plan.get("release")
    if not isinstance(release, str) or not release.strip():
        raise ValueError("Require a pinned source release")
    expected = plan.get("source_sha256")
    if not isinstance(expected, dict) or set(expected) != {INTERACTIONS, SKILLS} or not all(
        _checksum(value) for value in expected.values()
    ):
        raise ValueError("Require approved SHA-256 hashes for Interactions.csv and Skills.csv")
    if not _checksum(plan.get("run_configuration_sha256")):
        raise ValueError("Require a pinned run configuration")

    freeze_hash = _sha256(freeze_receipt)
    if freeze_hash != plan.get("protocol_freeze_sha256"):
        raise ValueError("Protocol freeze receipt checksum mismatch")

    selection_hash = None
    if role == "final":
        if validation_selection is None:
            raise PermissionError("Final access requires the approved validation selection receipt")
        selection_bytes = validation_selection.read_bytes()
        selection_hash = sha256(selection_bytes).hexdigest()
        if selection_hash != plan.get("validation_selection_sha256"):
            raise ValueError("Validation selection receipt checksum mismatch")
        selection = json.loads(selection_bytes)
        if (
            selection.get("scope") != "foundationalassist-validation-selection"
            or selection.get("release") != release
            or selection.get("source_sha256") != expected
            or selection.get("protocol_freeze_sha256") != freeze_hash
        ):
            raise PermissionError("Validation selection does not match the approved release and protocol")
    elif validation_selection is not None or "validation_selection_sha256" in plan:
        raise PermissionError("Validation access must not depend on final selection prerequisites")

    start_day = datetime.fromisoformat(start)
    return {
        "status": "authorized-pre-access",
        "scope": approval["scope"],
        "authorization_reference": reference,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "approved_plan_sha256": plan_hash,
        "plan": plan,
        "protocol_freeze_sha256": freeze_hash,
        "validation_selection_sha256": selection_hash,
        "access_policy": "Both CSVs are hashed and parsed. Each horizon excludes events at or after its end before event mapping.",
        "timestamp_policy": "Parse mixed end_time in UTC; naive values are treated as UTC.",
        "windows": [
            dict(start_utc=start, horizon_days=days,
                 exclusive_end_utc=(start_day + timedelta(days=days)).date().isoformat())
            for days in horizons
        ],
    }


def record_pre_access(output_directory, *, plan, approval, freeze_receipt, validation_selection=None):
    record = validate_pre_access(
        plan=plan, approval=approval, freeze_receipt=freeze_receipt, validation_selection=validation_selection,
    )
    output_directory.mkdir(exist_ok=False)
    path = output_directory / "access-ledger.json"
    _write_json(path, record)
    return path
