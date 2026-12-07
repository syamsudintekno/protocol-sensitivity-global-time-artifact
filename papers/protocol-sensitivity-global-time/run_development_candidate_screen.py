"""Run the internal candidate-size screen for the two draft development cells."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import pandas as pd

from development_diagnostics import UNITS, diagnose_cell


MODE = "development-candidate-screen"
WINDOWS = (("2020-01-01", "2020-02-01"), ("2021-01-01", "2021-02-01"))
INTERACTIONS = "Interactions.csv"
SKILLS = "Skills.csv"


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_csv(path, expected, columns):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")
        stream.seek(0)
        return pd.read_csv(stream, usecols=columns, dtype="string")


def _skill_mappings(skills):
    return {
        unit: {problem: tuple(values) for problem, values in
               skills.dropna(subset=["problem_id", unit]).groupby("problem_id")[unit]}
        for unit in UNITS
    }


def _map_bounded_rows(interactions, times, mappings, end):
    bounded = interactions.loc[times < pd.to_datetime(end, utc=True), ["user_id", "problem_id"]].copy()
    bounded["source_key"] = bounded.index
    bounded["end_time"] = times.loc[bounded.index]
    bounded.rename(columns={"user_id": "learner"}, inplace=True)
    for unit, mapping in mappings.items():
        bounded[unit] = [mapping.get(problem, ()) for problem in bounded["problem_id"]]
    return bounded


def run_candidate_screen(data_directory, output_directory, authorization):
    """Write a pre-access record and, on success, an internal aggregate report."""
    if authorization.get("scope") != MODE:
        raise ValueError(f"Authorization scope must be {MODE}")
    for field in ("authorization_reference", "release"):
        value = authorization.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Provide {field} before accessing release files")
    floor = authorization.get("min_reporting_learners")
    if type(floor) is not int or floor < 1:
        raise ValueError("Provide the approved positive min_reporting_learners")
    expected = authorization.get("source_sha256", {})
    if not isinstance(expected, dict) or any(
        not isinstance(expected.get(name), str) or not re.fullmatch(r"[a-f0-9]{64}", expected[name])
        for name in (INTERACTIONS, SKILLS)
    ):
        raise ValueError("Provide approved SHA-256 hashes for both source files")

    output_directory.mkdir(exist_ok=False)
    code_directory = Path(__file__).resolve().parent
    _write_json(output_directory / "access-ledger.json", dict(
        recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization_reference=authorization["authorization_reference"], release=authorization["release"],
        scope=MODE, result_visibility="internal-only", min_reporting_learners=floor,
        source_sha256={name: expected[name] for name in (INTERACTIONS, SKILLS)},
        code_sha256={name: _sha256(code_directory / name)
                     for name in ("run_development_candidate_screen.py", "development_diagnostics.py")},
        python=sys.version.split()[0], pandas=pd.__version__, previously_inspected_aggregate_counts=True,
        timestamp_policy="Mixed end_time formats; explicit offsets converted to UTC; naive values treated as UTC.",
        access_policy="Full CSV hashed and parsed. Each cell excludes events at or after its end before mapping.",
        windows=[dict(start_utc=start, exclusive_end_utc=end) for start, end in WINDOWS],
    ))

    interactions = _read_csv(data_directory / INTERACTIONS, expected[INTERACTIONS],
                             ["user_id", "problem_id", "end_time"])
    skills = _read_csv(data_directory / SKILLS, expected[SKILLS], ["problem_id", *UNITS])
    mappings = _skill_mappings(skills)
    times = pd.to_datetime(interactions["end_time"], format="mixed", utc=True, errors="coerce")
    results = []
    for start, end in WINDOWS:
        bounded = _map_bounded_rows(interactions, times, mappings, end)
        results.append(diagnose_cell(bounded, start, end, candidate_only=True, min_reporting_learners=floor))

    destination = output_directory / "candidate-screen.json"
    _write_json(destination, dict(
        status="internal-candidate-screen-complete", source_qa={
            "missing_or_unparseable_timestamps": int(times.isna().sum()),
        }, windows=results,
    ))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path)
    parser.add_argument("authorization_json", type=Path)
    parser.add_argument("output_directory", type=Path, help="A new directory for the access record and report")
    args = parser.parse_args()
    authorization = json.loads(args.authorization_json.read_text(encoding="utf-8"))
    run_candidate_screen(args.data_directory, args.output_directory, authorization)


if __name__ == "__main__":
    main()
