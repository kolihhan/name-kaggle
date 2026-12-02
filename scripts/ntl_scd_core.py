"""Source-conditioned categorical density with a frozen LM log-probability offset."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def collapse_logits(logits, keep):
    """Exact probabilities for selected vocabulary items plus one residual bucket."""
    assert logits.ndim == 2 and keep.ndim == 1 and 0 < len(keep) < logits.shape[1]
    z = logits.float()
    norm = torch.logsumexp(z, dim=1, keepdim=True)
    selected = z.index_select(1, keep) - norm
    tail = z.clone().index_fill_(1, keep, -torch.inf)
    other = torch.logsumexp(tail, dim=1, keepdim=True) - norm
    return torch.cat((selected, other), dim=1)

class DensityHead(nn.Module):
    def __init__(self, dim, buckets, classes=18, rank=32):
        super().__init__()
        self.down = nn.Linear(dim, rank)
        self.scale = nn.Parameter(torch.ones(classes, rank) + .02 * torch.randn(classes, rank))
        self.shift = nn.Parameter(.02 * torch.randn(classes, rank))
        self.up = nn.Linear(rank, buckets, bias=False)
        nn.init.zeros_(self.up.weight)
        self.bias = nn.Parameter(torch.zeros(classes, buckets))

    def context(self, hidden):
        return torch.tanh(self.down(F.layer_norm(hidden.float(), (hidden.shape[-1],))))

    def forward(self, hidden, base, source):
        h = self.context(hidden)
        correction = self.up(h * self.scale[source] + self.shift[source]) + self.bias[source]
        return F.log_softmax(base.float() + correction, dim=-1)

def score_sources(head, hidden, base, observed, nclass):
    h = head.context(hidden)
    correction = head.up(h[:, None] * head.scale[None] + head.shift[None]) + head.bias[None]
    probs = F.log_softmax(base.float()[:, None] + correction, dim=-1)
    return probs.gather(2, observed[:, None, None].expand(-1, nclass, 1)).squeeze(2)

def token_positions(offsets):
    return np.concatenate([np.arange(b-a, dtype=np.int16) for a,b in zip(offsets[:-1], offsets[1:])])

def position_reference(hidden, offsets, ntrain_docs):
    assert 0 < ntrain_docs < len(offsets)
    sizes = np.diff(offsets[:ntrain_docs+1])
    assert np.all(sizes > 0)
    sums = np.zeros((int(sizes.max()), hidden.shape[1]), dtype=np.float64)
    counts = np.zeros(len(sums), dtype=np.int64)
    for a,b in zip(offsets[:ntrain_docs], offsets[1:ntrain_docs+1]):
        n = b-a
        sums[:n] += np.asarray(hidden[a:b], dtype=np.float32)
        counts[:n] += 1
    assert np.all(counts > 0)
    return (sums / counts[:, None]).astype(np.float32)
