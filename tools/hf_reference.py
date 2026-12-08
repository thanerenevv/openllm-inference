"""Run Liquid's reference implementation (transformers, fp32) on token ids and
write teacher-forced logits as raw f32 [n][vocab].

usage: venv/bin/python -I hf_reference.py hf/ tokens.txt out.f32 [--text text.txt]
With --text, also checks that the HF tokenizer produces the same ids.
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, tok_path, out_path = sys.argv[1:4]
ids = [int(x) for x in open(tok_path).read().split()]

if "--text" in sys.argv:
    text = open(sys.argv[sys.argv.index("--text") + 1]).read()
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    # Models differ in whether a raw prompt starts with BOS; accept either form.
    hf_ids = tok(text, add_special_tokens=False)["input_ids"]
    if hf_ids != ids:
        with_bos = tok(text)["input_ids"]
        if with_bos == ids:
            hf_ids = with_bos
    same = hf_ids == ids
    print(f"tokenizer: {len(hf_ids)} HF ids vs {len(ids)} ours -> {'IDENTICAL' if same else 'DIFFERENT'}")
    if not same:
        for i, (a, b) in enumerate(zip(hf_ids, ids)):
            if a != b:
                print(f"  first difference at {i}: hf {hf_ids[i:i+5]} ours {ids[i:i+5]}")
                break

torch.set_grad_enabled(False)
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32)
model.eval()
out = model(torch.tensor([ids]), use_cache=False)
logits = out.logits[0].float().contiguous()
logits.numpy().tofile(out_path) if hasattr(logits, "numpy") else open(out_path, "wb").write(bytes(logits.untyped_storage()))
print(f"wrote {tuple(logits.shape)} logits")
