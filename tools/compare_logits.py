"""Compare two teacher-forced logit dumps ([n][vocab] raw f32).

usage: venv/bin/python -I compare_logits.py ref.f32 ours.f32 vocab [n_valid]
Reports mean/max KL(ref || ours), top-1 agreement and the largest logit gap.
"""
import sys

import torch

ref_p, ours_p, vocab = sys.argv[1], sys.argv[2], int(sys.argv[3])
n_valid = int(sys.argv[4]) if len(sys.argv) > 4 else vocab
ref = torch.frombuffer(bytearray(open(ref_p, "rb").read()), dtype=torch.float32).view(-1, vocab)[:, :n_valid]
ours = torch.frombuffer(bytearray(open(ours_p, "rb").read()), dtype=torch.float32).view(-1, vocab)[:, :n_valid]
assert ref.shape == ours.shape, (ref.shape, ours.shape)
lr, lo = ref.log_softmax(-1), ours.log_softmax(-1)
kl = (lr.exp() * (lr - lo)).sum(-1)
top1 = (ref.argmax(-1) == ours.argmax(-1)).float()
# Agreement where the reference is confident enough that a flip would matter.
pr = lr.exp()
top2 = pr.topk(2, -1).values
confident = (top2[:, 0] - top2[:, 1]) > 0.05
print(f"positions        {ref.shape[0]}")
print(f"KL mean / max    {kl.mean():.6f} / {kl.max():.6f} (at {int(kl.argmax())})")
print(f"top-1 agreement  {top1.mean() * 100:.2f}% overall, {top1[confident].mean() * 100:.2f}% where ref margin > 0.05")
print(f"max |logit diff| {(ref - ours).abs().max():.4f}")
for lo_, hi_ in [(0, 256), (256, 512), (512, ref.shape[0])]:
    if lo_ < ref.shape[0]:
        print(f"  KL mean positions {lo_}-{min(hi_, ref.shape[0])}: {kl[lo_:hi_].mean():.6f}")
