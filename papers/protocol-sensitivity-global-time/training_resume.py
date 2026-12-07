"""Training-state checkpoints for a fixed CPU schedule."""

from hashlib import file_digest
from math import isfinite

import torch


FORMAT = "scheduled-training-state-v1"


def save_training_resume(path, *, binding, completed_losses, adapter):
    """Save a complete state after a scheduled optimizer update."""
    if not completed_losses or any(not isfinite(loss) for loss in completed_losses):
        raise ValueError("Require a finite completed loss history")
    payload = {
        "format": FORMAT,
        "binding": binding,
        "completed_updates": len(completed_losses),
        "completed_losses": list(completed_losses),
        "adapter_state": adapter.training_state(),
    }
    with path.open("xb") as stream:
        torch.save(payload, stream)


def load_training_resume(path, *, expected_sha256, binding, adapter, maximum_updates):
    """Verify the pinned artifact and attempt identity before restoring state."""
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("Training resume checkpoint checksum mismatch")
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT or payload.get("binding") != binding:
        raise ValueError("Training resume checkpoint identity mismatch")
    losses = payload.get("completed_losses")
    if (
        not isinstance(losses, list) or not 0 < len(losses) <= maximum_updates
        or payload.get("completed_updates") != len(losses) or any(not isfinite(loss) for loss in losses)
    ):
        raise ValueError("Invalid training resume progress")
    adapter.restore_training_state(payload["adapter_state"])
    return tuple(losses)
