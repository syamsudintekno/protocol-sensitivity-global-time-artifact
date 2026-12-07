"""Ledger-backed preparation of bounded role inputs."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from development_diagnostics import UNITS
from release_access import record_pre_access
from run_development_candidate_screen import (
    INTERACTIONS, SKILLS, _map_bounded_rows, _read_csv, _skill_mappings,
)


@dataclass(frozen=True)
class BoundedCell:
    start_utc: str
    exclusive_end_utc: str
    rows: pd.DataFrame


@dataclass(frozen=True)
class PreparedRelease:
    access_ledger: Path
    run_configuration: dict
    cells: dict[int, BoundedCell]
    source_missing_or_unparseable_times: int


def prepare_release_inputs(
    data_directory, output_directory, *, plan, approval, run_configuration,
    freeze_receipt, validation_selection=None, check_configuration=None,
):
    """Verify inputs, record access, and retain only in-memory rows bounded per horizon."""
    config_bytes = run_configuration.read_bytes()
    if sha256(config_bytes).hexdigest() != plan.get("run_configuration_sha256"):
        raise ValueError("Run configuration checksum mismatch")
    configuration = json.loads(config_bytes)
    if not isinstance(configuration, dict):
        raise ValueError("Run configuration must be a JSON object")

    if check_configuration is not None:
        check_configuration(configuration)

    ledger = record_pre_access(
        output_directory, plan=plan, approval=approval, freeze_receipt=freeze_receipt,
        validation_selection=validation_selection,
    )
    authorized = json.loads(ledger.read_bytes())
    cells, missing_times = read_bounded_cells(
        data_directory, authorized["plan"]["source_sha256"], authorized["windows"],
    )
    return PreparedRelease(ledger, configuration, cells, missing_times)


def read_bounded_cells(data_directory, expected, windows):
    """Read checked cells after the calling workflow has recorded its ledger."""
    interactions = _read_csv(
        data_directory / INTERACTIONS, expected[INTERACTIONS], ["user_id", "problem_id", "end_time"],
    )
    skills = _read_csv(data_directory / SKILLS, expected[SKILLS], ["problem_id", *UNITS])
    mappings = _skill_mappings(skills)
    times = pd.to_datetime(interactions["end_time"], format="mixed", utc=True, errors="coerce")
    cells = {
        window["horizon_days"]: BoundedCell(
            window["start_utc"], window["exclusive_end_utc"],
            _map_bounded_rows(interactions, times, mappings, window["exclusive_end_utc"]),
        )
        for window in windows
    }
    return cells, int(times.isna().sum())
