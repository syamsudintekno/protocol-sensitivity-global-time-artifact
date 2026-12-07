"""Deterministic batch scheduling for the proposed unweighted BPR comparison."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

from src.baseline_data import TrainContext

from evaluation_checks import terminal_loss_flag


@dataclass(frozen=True)
class TripletBatch:
    users: np.ndarray
    positives: np.ndarray
    negatives: np.ndarray


@dataclass(frozen=True)
class TripletSchedule:
    eligible_edges: int
    skipped_edges: int
    updates: int
    batch_size: int

    @property
    def triplet_presentations(self) -> int:
        return self.updates * self.batch_size

    @property
    def epoch_equivalent(self) -> float:
        return self.triplet_presentations / self.eligible_edges


def initialization_seed(seed: int) -> int:
    """Derive the initialization seed separately from both sampling streams."""
    initialization, _, _ = np.random.SeedSequence(seed).spawn(3)
    return int(initialization.generate_state(1)[0])


def schedule_triplets(
    context: TrainContext, *, seed: int, updates: int, batch_size: int
) -> tuple[TripletSchedule, Iterator[TripletBatch]]:
    """Prepare a finite stream of full batches without altering the fit graph."""
    if any(type(value) is not int or value < 1 for value in (updates, batch_size)):
        raise ValueError("Require positive integer update and batch counts")
    unseen_counts = len(context.items) - context.seen.sum(axis=1)
    eligible = np.flatnonzero(unseen_counts[context.edge_users] > 0)
    if not len(eligible):
        raise ValueError("No positive edge has an unseen item for BPR sampling")
    order = np.lexsort((context.edge_items[eligible], context.edge_users[eligible]))
    stable_edges = eligible[order]
    # Reserve the first child stream for model initialization in the trainer.
    _, positive_seed, negative_seed = np.random.SeedSequence(seed).spawn(3)
    positive_rng = np.random.default_rng(positive_seed)
    negative_rng = np.random.default_rng(negative_seed)
    shifted_seen = {}
    for user in np.unique(context.edge_users[stable_edges]):
        seen_items = np.flatnonzero(context.seen[user])
        shifted_seen[user] = seen_items - np.arange(len(seen_items))

    def batches():
        permutation = positive_rng.permutation(stable_edges)
        offset = 0
        for _ in range(updates):
            indices = np.empty(batch_size, dtype=np.intp)
            filled = 0
            while filled < batch_size:
                if offset == len(permutation):
                    permutation = positive_rng.permutation(stable_edges)
                    offset = 0
                take = min(batch_size - filled, len(permutation) - offset)
                indices[filled:filled + take] = permutation[offset:offset + take]
                offset += take
                filled += take

            users = context.edge_users[indices]
            unseen_ranks = negative_rng.integers(unseen_counts[users])
            negatives = np.empty(batch_size, dtype=np.intp)
            grouped = np.argsort(users, kind="stable")
            breaks = np.flatnonzero(np.diff(users[grouped])) + 1
            for positions in np.split(grouped, breaks):
                user = users[positions[0]]
                ranks = unseen_ranks[positions]
                # Map uniform ranks in the unseen complement to catalog indices.
                negatives[positions] = ranks + np.searchsorted(shifted_seen[user], ranks, side="right")
            yield TripletBatch(users, context.edge_items[indices], negatives)

    schedule = TripletSchedule(len(eligible), len(context.edge_users) - len(eligible), updates, batch_size)
    return schedule, batches()


@dataclass(frozen=True)
class ScheduledFitReceipt:
    schedule: TripletSchedule
    realized_updates: int
    realized_triplets: int
    terminal_losses: tuple[float, ...]
    terminal_loss_flagged: bool


def run_scheduled_updates(
    context: TrainContext,
    update_batch: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    *,
    seed: int,
    updates: int,
    batch_size: int,
    loss_block_size: int,
    loss_denominator_floor: float,
    loss_threshold: float,
    completed_losses: Sequence[float] = (),
    record_update: Callable[[int, float], None] | None = None,
) -> ScheduledFitReceipt:
    """Drive a batch updater and check the fixed terminal window without targets."""
    if type(loss_block_size) is not int or loss_block_size < 1 or updates < 2 * loss_block_size:
        raise ValueError("Require two complete terminal loss blocks")
    if not isfinite(loss_denominator_floor) or loss_denominator_floor <= 0:
        raise ValueError("Require a finite positive loss denominator floor")
    if not isfinite(loss_threshold) or loss_threshold < 0:
        raise ValueError("Require a finite nonnegative loss threshold")
    schedule, stream = schedule_triplets(context, seed=seed, updates=updates, batch_size=batch_size)
    if len(completed_losses) > updates or any(not isfinite(loss) for loss in completed_losses):
        raise ValueError("Invalid completed loss history")
    losses = dict(enumerate(completed_losses, start=1))
    realized_triplets = len(completed_losses) * batch_size
    for update, batch in enumerate(stream, start=1):
        if update <= len(completed_losses):
            continue
        loss = update_batch(batch.users, batch.positives, batch.negatives)
        if not isfinite(loss):
            raise FloatingPointError(f"Nonfinite ranking loss at scheduled update {update}")
        losses[update] = loss
        realized_triplets += len(batch.users)
        if record_update is not None:
            record_update(update, loss)
    return ScheduledFitReceipt(
        schedule=schedule,
        realized_updates=len(losses),
        realized_triplets=realized_triplets,
        terminal_losses=tuple(losses[step] for step in range(updates - 2 * loss_block_size + 1, updates + 1)),
        terminal_loss_flagged=terminal_loss_flag(
            losses, terminal_update=updates, block_size=loss_block_size,
            denominator_floor=loss_denominator_floor, threshold=loss_threshold,
        ),
    )
