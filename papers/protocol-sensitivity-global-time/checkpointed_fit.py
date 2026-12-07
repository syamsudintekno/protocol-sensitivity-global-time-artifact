"""Checkpoint one scheduled fit behind a synthetic evaluation ledger."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from src.baseline_data import array_hash, digest

from evaluation_ranking import FactorOutput
from run_development_candidate_screen import _sha256, _write_json
from synthetic_evaluation_run import FitArtifact
from training_schedule import initialization_seed, run_scheduled_updates
from training_resume import load_training_resume, save_training_resume


def run_checkpointed_fit(
    context, configuration, output_directory, *, access_ledger, adapter_factory,
    resume_checkpoint=None, resume_checkpoint_sha256=None, save_at_update=None,
):
    """Run one scheduled fit with a supplied adapter and record a terminal checkpoint."""
    ledger_bytes = access_ledger.read_bytes()
    ledger = json.loads(ledger_bytes)
    if ledger.get("scope") != "synthetic-only":
        raise PermissionError("This checkpoint runner requires a synthetic-only ledger")
    plan = ledger["plan"]
    model, seed, protocol = configuration["model"], configuration["seed"], configuration["protocol"]
    identity = dict(model=model, seed=seed, protocol=protocol)
    if ledger.get("purpose") == "validation-selection":
        planned_hash = ledger["plan_sha256"]
        settings = (plan.get("scheduled_cell") or {}).get("fit_schedule")
        seeds = plan["validation_seeds"]
        trial = configuration.get("trial")
        configured = plan["grid"].get(model, {}).get(trial)
        identity["trial"] = trial
    else:
        planned_hash = ledger["configuration_sha256"]
        settings = plan.get("fit_schedule")
        seeds = plan["seeds"]
        configured = plan["configurations_by_protocol"].get(protocol, {}).get(model)
    if digest(plan) != planned_hash:
        raise ValueError("Ledger plan fingerprint mismatch")
    if not isinstance(settings, dict):
        raise ValueError("Ledger must record the planned fit schedule")
    if (
        protocol not in ("calendar", "role_bounded") or configured is None or seed not in seeds
        or configuration != {**configured, **identity}
    ):
        raise ValueError("Fit configuration was not scheduled in the ledger")
    if (resume_checkpoint is None) != (resume_checkpoint_sha256 is None):
        raise ValueError("Provide both a training resume checkpoint and its checksum")
    if save_at_update is not None and (
        type(save_at_update) is not int or not 1 <= save_at_update <= settings["updates"]
    ):
        raise ValueError("Resume checkpoint step must fall inside the scheduled updates")
    output_directory.mkdir(exist_ok=False)
    actual_configuration = {**configuration, "initialization_seed": initialization_seed(seed)}
    ledger_hash = sha256(ledger_bytes).hexdigest()
    module_dir = Path(__file__).resolve().parent
    binding = {
        "graph_sha256": context.fingerprint,
        "access_ledger_sha256": ledger_hash,
        "configuration_sha256": digest(actual_configuration),
        "fit_schedule_sha256": digest(settings),
        "code_sha256": {name: _sha256(module_dir / name) for name in (
            "checkpointed_fit.py", "training_schedule.py", "training_resume.py",
            "../../src/model_adapter.py", "../../src/models/bpr_mf.py",
            "../../src/models/lightgcn.py", "../../src/models/lightgcnpp.py",
        )},
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    plan_path = output_directory / "fit-plan.json"
    _write_json(plan_path, {
        "scope": "synthetic-only",
        "graph_sha256": context.fingerprint,
        "access_ledger_sha256": ledger_hash,
        "requested_configuration": configuration,
        "adapter_configuration": actual_configuration,
        "fit_schedule": settings,
        "resume_binding": binding,
        "resumed_from_sha256": resume_checkpoint_sha256,
        "save_at_update": save_at_update,
    })
    adapter = adapter_factory(context, actual_configuration)
    completed_losses = ()
    if resume_checkpoint is not None:
        completed_losses = load_training_resume(
            resume_checkpoint, expected_sha256=resume_checkpoint_sha256, binding=binding,
            adapter=adapter, maximum_updates=settings["updates"],
        )
    if save_at_update is not None and save_at_update <= len(completed_losses):
        raise ValueError("Resume checkpoint step must follow restored progress")
    loss_log = list(completed_losses)
    resume_path = output_directory / "training-resume.pt"

    def record_update(update, loss):
        loss_log.append(loss)
        if update == save_at_update:
            save_training_resume(
                resume_path, binding=binding, completed_losses=loss_log, adapter=adapter,
            )

    receipt = run_scheduled_updates(
        context, adapter.fit_batch, seed=seed, completed_losses=completed_losses,
        record_update=record_update if save_at_update is not None else None, **settings,
    )
    user_factors, item_factors = adapter.inference_factors()
    if not all(np.isfinite(factors).all() for factors in (user_factors, item_factors)):
        raise FloatingPointError("Nonfinite factors at the terminal update")
    if (
        user_factors.ndim != 2 or item_factors.ndim != 2
        or user_factors.shape[0] != len(context.users)
        or item_factors.shape[0] != len(context.items)
        or user_factors.shape[1] != item_factors.shape[1]
        or user_factors.shape[1] == 0
    ):
        raise ValueError("Terminal factors do not match the training graph axes")
    checkpoint = output_directory / "checkpoint.pt"
    adapter.save_checkpoint(checkpoint)
    complete_path = output_directory / "fit-complete.json"
    _write_json(complete_path, {
        "scope": "synthetic-only",
        "fit_plan_sha256": _sha256(plan_path),
        "access_ledger_sha256": ledger_hash,
        "graph_sha256": context.fingerprint,
        "checkpoint_sha256": _sha256(checkpoint),
        "restored_updates": len(completed_losses),
        "executed_updates": receipt.realized_updates - len(completed_losses),
        "resumed_from_sha256": resume_checkpoint_sha256,
        "training_resume_sha256": _sha256(resume_path) if resume_path.exists() else None,
        "user_factors_sha256": array_hash(user_factors),
        "item_factors_sha256": array_hash(item_factors),
        "training": asdict(receipt),
        "epoch_equivalent": receipt.schedule.epoch_equivalent,
    })
    return FitArtifact(
        context.fingerprint, digest(configuration),
        FactorOutput(context.users, context.items, user_factors, item_factors),
        fit_receipt_sha256=_sha256(complete_path),
    )
