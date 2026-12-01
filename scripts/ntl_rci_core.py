import numpy as np

def plan_epoch(prompts,labels,blocks,rng):
    prompts=np.asarray(prompts);labels=np.asarray(labels)
    groups=[]
    for p in np.unique(prompts):
        ix=np.flatnonzero(prompts==p)
        m={int(labels[i]):int(i) for i in ix}
        assert len(m)==len(ix)
        groups.append(m)
    assert len(groups)%2==0 and sorted(x for b in blocks for x in b)==list(range(18))
    order=rng.permutation(len(groups));batches=[]
    for j in range(0,len(order),2):
        a,b=groups[order[j]],groups[order[j+1]]
        for bi in rng.permutation(len(blocks)):
            block=blocks[bi]
            common=[int(k) for k in rng.permutation(block) if k in a and k in b]
            if len(common)>1:batches.append((np.array([a[k] for k in common]+[b[k] for k in common]),len(common)))
            elif common:batches.append((np.array([a[common[0]],b[common[0]]]),0))
        extra=[a[k] for k in a.keys()-b.keys()]+[b[k] for k in b.keys()-a.keys()]
        if extra:batches.append((np.array(extra),0))
    assert np.array_equal(np.sort(np.concatenate([x for x,_ in batches])),np.arange(len(labels)))
    return batches

def reference_loss(embedding,k):
    import torch
    from torch.nn import functional as F
    assert k>1 and len(embedding)==2*k
    z=F.normalize(embedding.float(),dim=-1)
    sim=10*(z[:k]@z[k:].T)
    y=torch.arange(k,device=z.device)
    return .5*(F.cross_entropy(sim,y)+F.cross_entropy(sim.T,y))

def bank_scores(query,bank,labels,nclass):
    import torch,math
    from torch.nn import functional as F
    s=10*(F.normalize(query.float(),dim=-1)@F.normalize(bank.float(),dim=-1).T)
    y=torch.as_tensor(labels,device=s.device)
    out=[]
    for k in range(nclass):
        sel=y==k;n=int(sel.sum())
        assert n>0
        out.append(torch.logsumexp(s[:,sel],dim=1)-math.log(n))
    return torch.stack(out,dim=1)

def shuffle_by_prompt(prompts,labels,rng):
    out=np.array(labels,copy=True)
    for p in np.unique(prompts):
        idx=np.flatnonzero(np.asarray(prompts)==p)
        out[idx]=rng.permutation(out[idx])
    return out
