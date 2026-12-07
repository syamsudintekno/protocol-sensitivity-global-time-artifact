"""Strict development-only contexts. Targets are never supplied to model constructors."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from .data import DevelopmentData

ALLOWED = ("development_graph_edges.parquet", "development_catalog.parquet", "validation_targets.parquet")

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""): h.update(b)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def array_hash(a):
    return hashlib.sha256(str((a.shape, str(a.dtype))).encode() + a.tobytes()).hexdigest()

def readonly(a):
    a.setflags(write=False)
    return a

@dataclass(frozen=True)
class TrainContext:
    users: tuple
    items: tuple
    edge_users: np.ndarray
    edge_items: np.ndarray
    seen: np.ndarray
    fingerprint: str

@dataclass(frozen=True)
class ValidationContext:
    target_indices: np.ndarray
    target_visible: np.ndarray
    fingerprint: str

def train_from_tables(graph, catalog, *, min_unseen=10):
    users = tuple(sorted(set(graph["user_id"])))
    items = tuple(sorted(catalog["skill_id"]))
    if len(items) != len(set(items)) or not users or not items: raise ValueError("Invalid catalog/cohort")
    ui, ii = {u:i for i,u in enumerate(users)}, {s:i for i,s in enumerate(items)}
    eu = np.asarray([ui[u] for u in graph["user_id"]], dtype=np.int64)
    ei = np.asarray([ii[s] for s in graph["skill_id"]], dtype=np.int64)
    seen = np.zeros((len(users),len(items)), dtype=bool)
    seen[eu,ei] = True
    if int(seen.sum()) != len(eu): raise ValueError("Duplicate graph edges")
    if not np.all((~seen).sum(1) >= min_unseen):
        message = "Every learner needs at least ten candidates" if min_unseen == 10 else (
            f"Every learner needs at least {min_unseen} unseen training items"
        )
        raise ValueError(message)
    fingerprint=digest({"users":users,"items":items,"eu":array_hash(eu),"ei":array_hash(ei),"seen":array_hash(seen)})
    return TrainContext(users,items,readonly(eu),readonly(ei),readonly(seen),fingerprint)

def validation_from_table(train,targets,*,recompute_visibility=False):
    users,items,seen=train.users,train.items,train.seen
    ii={s:i for i,s in enumerate(items)}
    if len(targets["user_id"]) != len(users) or set(targets["user_id"]) != set(users):
        raise ValueError("Exactly one target per training learner required")
    by_user = dict(zip(targets["user_id"],zip(targets["skill_id"],targets["globally_prefix_visible"])))
    ti = np.asarray([ii.get(by_user[u][0],-1) for u in users], dtype=np.int64)
    tv = ti>=0 if recompute_visibility else np.asarray([by_user[u][1] for u in users],dtype=bool)
    if not np.array_equal(tv,ti>=0): raise ValueError("Visibility/catalog mismatch")
    rows=np.flatnonzero(tv)
    if not len(rows) or seen[rows,ti[rows]].any(): raise ValueError("Seen target or no evaluable targets")
    return ValidationContext(readonly(ti),readonly(tv),digest({"ti":array_hash(ti),"tv":array_hash(tv)}))

def from_tables(graph,catalog,targets):
    train=train_from_tables(graph,catalog)
    return train,validation_from_table(train,targets)

def load_train_development(root):
    root=Path(root)
    expected=json.loads((root/"stages/stage2_baselines/configs/contemporary/development_manifest.json").read_text())
    actual={name:file_hash(root/"data/canonical"/name) for name in ALLOWED[:2]}
    if actual!={name:expected["sha256"][name] for name in ALLOWED[:2]}: raise ValueError("Training artifact drift")
    loader=DevelopmentData(root/"data/canonical")
    return train_from_tables(loader.graph().to_pydict(),loader.catalog().to_pydict()),actual

def load_development(root):
    root=Path(root)
    expected=json.loads((root/"stages/stage2_baselines/configs/contemporary/development_manifest.json").read_text())
    actual={name:file_hash(root/"data/canonical"/name) for name in ALLOWED}
    if actual != expected["sha256"]: raise ValueError("Frozen development artifact drift")
    loader=DevelopmentData(root/"data/canonical")
    train,validation=from_tables(loader.graph().to_pydict(),loader.catalog().to_pydict(),loader.targets().to_pydict())
    audit={"input_sha256":actual,"files_accessed":loader.accessed,"train_fingerprint":train.fingerprint,
           "target_fingerprint":validation.fingerprint,"candidate_fingerprint":array_hash(~train.seen),
           "users":len(train.users),"items":len(train.items),"edges":len(train.edge_users),
           "validation_overlap":0,"candidate_min":int((~train.seen).sum(1).min()),
           "candidate_max":int((~train.seen).sum(1).max()),"candidate_mean":float((~train.seen).sum(1).mean()),
           "evaluable":int(validation.target_visible.sum()),"cold":int((~validation.target_visible).sum()),
           "test_intersection":"NOT_EXECUTED_TEST_CLOSED","provenance":"Stage4 pre-test byte snapshot; original Stage1 manifest missing"}
    return train,validation,audit
