"""New implementation of the pinned geon0325/LightGCNpp code/ equations.
Reference a394f79a7aceb8f485f6bcb549b4865fe83f1d49, model.py and dataloader.py.
"""
import numpy as np
import torch
from torch import nn

def weighted_adjacency(eu, ei, n_users, n_items, alpha, beta):
    rows=torch.tensor(np.concatenate([eu,ei+n_users]),dtype=torch.long)
    cols=torch.tensor(np.concatenate([ei+n_users,eu]),dtype=torch.long)
    degree=torch.bincount(rows,minlength=n_users+n_items).float()
    values=degree[rows].pow(-alpha)*degree[cols].pow(-beta)
    if not torch.isfinite(values).all(): raise ValueError("Invalid graph weights")
    return torch.sparse_coo_tensor(torch.stack([rows,cols]),values,(n_users+n_items,)*2,check_invariants=True).coalesce()

class LightGCNPP(nn.Module):
    def __init__(self,n_users,n_items,dim,layers,seed,gamma):
        super().__init__()
        if layers<1 or not 0<=gamma<=1: raise ValueError("Invalid layers/gamma")
        torch.manual_seed(seed)
        self.n_users,self.n_items,self.layers,self.gamma=n_users,n_items,layers,gamma
        self.embedding_user=nn.Embedding(n_users,dim)
        self.embedding_item=nn.Embedding(n_items,dim)
        nn.init.normal_(self.embedding_user.weight,std=.1)
        nn.init.normal_(self.embedding_item.weight,std=.1)

    def propagate(self,adjacency):
        initial=torch.cat([self.embedding_user.weight,self.embedding_item.weight])
        current=initial
        propagated=[]
        for _ in range(self.layers):
            current=current/(current.norm(dim=1,keepdim=True)+1e-12)
            current=torch.sparse.mm(adjacency,current)
            propagated.append(current)
        result=self.gamma*initial+(1-self.gamma)*torch.stack(propagated).mean(0)
        return result[:self.n_users],result[self.n_users:]

    def regularization(self,users,pos,neg):
        return .5*(self.embedding_user(users).square().sum()+self.embedding_item(pos).square().sum()+
                   self.embedding_item(neg).square().sum())/len(users)
