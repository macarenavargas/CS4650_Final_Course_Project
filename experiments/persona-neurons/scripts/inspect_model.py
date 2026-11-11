"""Download Qwen3.5-0.8B, print its structure, and record the revision."""
import json, sys, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from huggingface_hub import HfApi

name = "Qwen/Qwen3.5-0.8B"
info = HfApi().model_info(name)
print("revision:", info.sha)
cfg = AutoConfig.from_pretrained(name, revision=info.sha)
print(cfg)
tok = AutoTokenizer.from_pretrained(name, revision=info.sha)
model = AutoModelForCausalLM.from_pretrained(name, revision=info.sha, dtype=torch.bfloat16)
print(model)
print("mps available:", torch.backends.mps.is_available())
msgs = [{"role": "user", "content": "Introduce yourself."}]
try:
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError as e:
    print("enable_thinking unsupported:", e); s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(repr(s))
