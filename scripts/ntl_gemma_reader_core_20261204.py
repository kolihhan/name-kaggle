"""Independent Gemma reader reconstruction from public tensor manifest.
No donor code, no label-order inference. Never score a label without a verified mapping.
"""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

READOUT = (3, 6, 10, 14, 18, 22, 26, 30)
WIDTH = 3840
ADAPTER_SHA = 'dc46b3ea2b63b3a001b224912855302ff8bb3af31e52f0e440fce6dcb82900d4'


def verify(path, expected=ADAPTER_SHA):
    with Path(path).open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == expected


class Reader(nn.Module):
    """Candidate reconstruction: raw post-block mean pool, skip BOS, layernorm, concat.
    Exact publisher operation order, epsilon, tokenizer and label order remain unconfirmed.
    """
    def __init__(self, width=WIDTH, readout=READOUT, classes=18):
        super().__init__()
        self.width, self.readout = width, tuple(readout)
        self.head_norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.readout)
        self.head = nn.Linear(width * len(self.readout), classes)
        self.centered_head = nn.Linear(width * len(self.readout), classes)

    def pool(self, states, mask):
        assert len(states) == len(self.readout)
        mask = mask.bool().clone()
        assert mask.ndim == 2 and mask[:, 0].all(), 'requires right padding and first real token'
        mask[:, 0] = False
        assert mask.any(1).all(), 'empty after first-token removal'
        parts = []
        for s, norm in zip(states, self.head_norms):
            assert s.shape == (*mask.shape, self.width)
            m = mask[..., None].to(s.dtype)
            pooled = (s.float() * m).sum(1) / m.sum(1).float()
            parts.append(norm(pooled))
        return torch.cat(parts, dim=-1)

    def forward(self, states, mask):
        return self.head(self.pool(states, mask))


def load_heads(reader, tensors):
    state = reader.state_dict()
    expected = set(state)
    assert set(tensors) == expected
    for k, v in tensors.items():
        assert tuple(v.shape) == tuple(state[k].shape) and torch.isfinite(v).all(), k
    reader.load_state_dict(tensors, strict=True)


def install_adapters(backbone, tensors, rank=16, alpha=32):
    """Exact published module names and tensor shapes; no arbitrary code execution."""
    pairs = {}
    for k, v in tensors.items():
        assert k.startswith('backbone.') and k.endswith(('.lora_a', '.lora_b')), k
        name, side = k[len('backbone.'):].rsplit('.', 1)
        pairs.setdefault(name, {})[side] = v
    handles = []
    for name, pair in pairs.items():
        mod = backbone.get_submodule(name)
        assert set(pair) == {'lora_a', 'lora_b'}, name
        a, b = pair['lora_a'], pair['lora_b']
        assert a.shape == (rank, mod.in_features) and b.shape == (mod.out_features, rank), name
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), name
        def hook(module, args, output, a=a, b=b):
            x = args[0]
            delta = F.linear(F.linear(x.float(), a.to(x.device)), b.to(x.device))
            return output + (delta * (alpha / rank)).to(output.dtype)
        handles.append(mod.register_forward_hook(hook))
    return handles


def capture(backbone, reader, **kwargs):
    """Read raw layer outputs via hooks, avoiding final norm/hidden-state indexing ambiguity."""
    assert len(backbone.layers) == max(reader.readout)
    states, handles = {}, []
    def save(k):
        def hook(_m, _args, output):
            states[k] = output[0] if isinstance(output, tuple) else output
        return hook
    for k in reader.readout:
        handles.append(backbone.layers[k-1].register_forward_hook(save(k)))
    try:
        backbone(**kwargs, use_cache=False)
        assert set(states) == set(reader.readout)
        return reader([states[k] for k in reader.readout], kwargs['attention_mask'])
    finally:
        for h in handles:
            h.remove()


def selftest():
    torch.manual_seed(42)
    reader = Reader(width=4, readout=(1,2), classes=3).eval()
    states = [torch.randn(2,5,4) for _ in range(2)]
    mask = torch.tensor([[1,1,1,0,0],[1,1,1,1,0]])
    a = reader(states,mask)
    changed = [s.clone() for s in states]
    for s in changed:
        s[:,0] = 99
        s[~mask.bool()] = -99
    assert torch.equal(a, reader(changed,mask))
    load_heads(reader, {k:v.clone() for k,v in reader.state_dict().items()})
    backbone=nn.Module();backbone.proj=nn.Linear(4,3,bias=False)
    x=torch.randn(2,4);base=backbone.proj(x)
    lora_a=torch.randn(2,4);lora_b=torch.randn(3,2)
    h=install_adapters(backbone, {'backbone.proj.lora_a':lora_a,'backbone.proj.lora_b':lora_b},rank=2,alpha=4)
    assert torch.allclose(backbone.proj(x),base+2*F.linear(F.linear(x,lora_a),lora_b))
    for v in h:v.remove()
    assert torch.equal(backbone.proj(x),base)
    print('NTL_GEMMA_CORE_SELFTEST_OK synthetic engineering only',flush=True)


if __name__ == '__main__':
    selftest()
