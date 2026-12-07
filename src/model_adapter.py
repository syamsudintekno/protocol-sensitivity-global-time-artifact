"""Shared training/scoring/checkpoint contract; validation remains in the runner."""
from pathlib import Path
import copy
import numpy as np
import torch
from .baseline_data import digest
from .models.bpr_mf import BPRMF, sample_unseen, train_batch, train_epoch
from .models.lightgcn import LightGCN, normalized_bipartite_adjacency, bpr_loss
from .models.lightgcnpp import LightGCNPP, weighted_adjacency

class ModelAdapter:
    def __init__(self,train,config):
        self.train_context=train
        self.config=copy.deepcopy(config)
        self.family=config["model"]
        self.rng=np.random.default_rng(int(config["seed"]))
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(int(config["cpu_threads"]))
        n,m=len(train.users),len(train.items)
        dim = int(config["embedding_dim"])
        seed = int(config.get("initialization_seed", config["seed"]))
        self._factors=None
        self.cl_rng=np.random.default_rng(int(config["seed"])+1)
        self.graph_audit={"train_fingerprint":train.fingerprint,"source_edges":len(train.edge_users)}
        if self.family=="bpr_mf":
            self.model=BPRMF.initialize(n,m,dim,seed)
            return
        if self.family=="lightgcn":
            self.model=LightGCN(n,m,dim,int(config["layers"]),seed)
            self.adjacency=normalized_bipartite_adjacency(train.edge_users.copy(),train.edge_items.copy(),n,m,torch.device("cpu"))
        elif self.family=="lightgcnpp":
            self.model=LightGCNPP(n,m,dim,int(config["layers"]),seed,float(config["gamma"]))
            self.adjacency=weighted_adjacency(train.edge_users,train.edge_items,n,m,float(config["alpha"]),float(config["beta"]))
        elif self.family=="lightgcl":
            from .train_graph_views import build_svd
            from .models.lightgcl import LightGCL
            self.adjacency,u,sv,v,self.graph_audit=build_svd(train,int(config["svd_rank"]),seed)
            self.model=LightGCL(n,m,dim,int(config["layers"]),seed,u,sv,v,float(config["dropout"]))
        else:
            raise ValueError("Unsupported model")
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=float(config["learning_rate"]))

    def fit(self):
        """One complete configured epoch, with no target/validation argument."""
        c,t=self.config,self.train_context
        self._factors=None
        if self.family=="bpr_mf":
            loss=train_epoch(self.model,t.edge_users,t.edge_items,t.seen,rng=self.rng,
                learning_rate=c["learning_rate"],l2=c["l2"],batch_size=c["batch_size"])
            if not np.isfinite(loss): raise FloatingPointError("Nonfinite loss")
            return {"bpr_loss":loss,"optimizer_steps":int(np.ceil(len(t.edge_users)/c["batch_size"])),
                    "edge_exposures":len(t.edge_users)}
        self.model.train()
        order=self.rng.permutation(len(t.edge_users))
        records=[]
        for start in range(0,min(len(order),c["steps_per_epoch"]*c["batch_size"]),c["batch_size"]):
            idx=order[start:start+c["batch_size"]]
            un,pn=t.edge_users[idx],t.edge_items[idx]
            nn=sample_unseen(self.rng,un,t.seen,len(t.items))
            records.append(self._fit_graph_batch(un, pn, nn))
        if not records: raise ValueError("No training steps")
        return {"bpr_loss":float(np.mean([r[0] for r in records])),"total_loss":float(np.mean([r[1] for r in records])),
                "optimizer_steps":len(records),"edge_exposures":sum(r[2] for r in records),"contrastive_loss":float(np.mean([r[3] for r in records]))}

    def fit_batch(self, users, positives, negatives):
        """Apply one externally scheduled batch and report mean BPR ranking loss."""
        if len(users) == 0 or len(users) != len(positives) or len(users) != len(negatives):
            raise ValueError("Require equally sized, nonempty BPR triplet arrays")
        self._factors = None
        if self.family == "bpr_mf":
            loss = train_batch(
                self.model, users, positives, negatives,
                learning_rate=self.config["learning_rate"], l2=self.config["l2"],
            ) / len(users)
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            return loss
        self.model.train()
        return self._fit_graph_batch(users, positives, negatives)[0]

    def _fit_graph_batch(self, users, positives, negatives):
        c, t = self.config, self.train_context
        u,p,n=map(torch.tensor,(users,positives,negatives))
        self.optimizer.zero_grad(set_to_none=True)
        cl=None
        if self.family=="lightgcl":
            anchors=int(c["cl_anchor_size"])
            ua=u[torch.tensor(self.cl_rng.choice(len(u),min(anchors,len(u)),replace=False))]
            all_items=torch.cat([p,n])
            ia=all_items[torch.tensor(self.cl_rng.choice(len(all_items),min(anchors,len(all_items)),replace=False))]
            loss,ranking,cl=self.model.objective(self.adjacency,u,p,n,ua,ia,c["temperature"],c["cl_weight"],c["l2"])
        else:
            uf,it=self.model.propagate(self.adjacency)
            ranking=bpr_loss(uf,it,u,p,n)
            if self.family=="lightgcnpp": reg=self.model.regularization(u,p,n)
            else:
                ego=self.model.embedding.weight
                reg=(ego[u].square().sum()+ego[len(t.users)+p].square().sum()+ego[len(t.users)+n].square().sum())/len(u)
            loss=ranking+c["l2"]*reg
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite loss")
        loss.backward()
        if any(x.grad is not None and not torch.isfinite(x.grad).all() for x in self.model.parameters()):
            raise FloatingPointError("Nonfinite gradient")
        self.optimizer.step()
        return (
            float(ranking.detach()), float(loss.detach()), len(users),
            float(cl.detach()) if cl is not None else 0.0,
        )

    def inference_factors(self):
        if self._factors is None:
            if self.family=="bpr_mf": values=self.model.user_factors,self.model.item_factors
            else:
                self.model.eval()
                with torch.no_grad(): values=tuple(x.numpy() for x in self.model.propagate(self.adjacency))
            self._factors=tuple(np.array(x,copy=True) for x in values)
            if not all(np.isfinite(x).all() for x in self._factors): raise FloatingPointError("Nonfinite factors")
        return self._factors

    def score_all(self,user_indices):
        uf,it=self.inference_factors()
        return uf[np.asarray(user_indices,dtype=np.int64)] @ it.T

    def state(self):
        if self.family=="bpr_mf":
            return {"user_factors":torch.tensor(self.model.user_factors),"item_factors":torch.tensor(self.model.item_factors)}
        return {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}

    def restore(self,state):
        if self.family=="bpr_mf":
            self.model.user_factors=state["user_factors"].numpy().copy()
            self.model.item_factors=state["item_factors"].numpy().copy()
        else: self.model.load_state_dict(state)
        self._factors=None

    def training_state(self):
        """Snapshot parameters, optimizer, and adapter RNG state for scheduled resume."""
        return {
            "model": self.state(),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()) if hasattr(self, "optimizer") else None,
            "numpy_rng": copy.deepcopy(self.rng.bit_generator.state),
            "contrastive_rng": copy.deepcopy(self.cl_rng.bit_generator.state),
            "torch_cpu_rng": torch.get_rng_state(),
        }

    def restore_training_state(self, state):
        optimizer = getattr(self, "optimizer", None)
        if (optimizer is None) != (state["optimizer"] is None):
            raise ValueError("Training checkpoint optimizer mismatch")
        self.restore(state["model"])
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        self.rng.bit_generator.state = state["numpy_rng"]
        self.cl_rng.bit_generator.state = state["contrastive_rng"]
        torch.set_rng_state(state["torch_cpu_rng"])

    def save_checkpoint(self,path):
        payload={"format":1,"config":self.config,"train_fingerprint":self.train_context.fingerprint,
                 "users":list(self.train_context.users),"items":list(self.train_context.items),"state":self.state(),
                 "graph_audit":self.graph_audit,"purpose":"inference; not exact optimizer resume"}
        with Path(path).open("xb") as f: torch.save(payload,f)

    def load_checkpoint(self,path):
        payload=torch.load(path,map_location="cpu",weights_only=True)
        t=self.train_context
        if payload["format"]!=1 or payload["train_fingerprint"]!=t.fingerprint or payload["config"]!=self.config:
            raise ValueError("Checkpoint graph/config mismatch")
        if payload["users"]!=list(t.users) or payload["items"]!=list(t.items): raise ValueError("Checkpoint mapping mismatch")
        self.restore(payload["state"])
