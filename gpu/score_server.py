"""Runs the behaviour model on one GPU and returns option probabilities.

Standard-library HTTP on 127.0.0.1 only; reach it from elsewhere through an SSH tunnel.
Nothing about the prompts is logged.
"""
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

MODEL = Path(os.environ["MODEL_DIR"])
ADAPTER = os.environ.get("ADAPTER_DIR", "")
TOKEN = os.environ["BEHAVIOR_MODEL_TOKEN"]
assert len(TOKEN) >= 16
TOKENS_PER_BATCH = int(os.environ.get("TOKENS_PER_BATCH", "24000"))
NAME = MODEL.name + ("+" + "/".join(Path(ADAPTER).parts[-3:]) if ADAPTER else "")

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
IDS = [tok.encode(c, add_special_tokens=False) for c in "ABCDEF"]
assert all(len(i) == 1 for i in IDS)
IDS = [i[0] for i in IDS]
net = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL, device_map={"": "cuda:0"}, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
if ADAPTER:
    from peft import PeftModel
    net = PeftModel.from_pretrained(net, ADAPTER)
net.eval()
gpu = threading.Lock()


def encode(it):
    msgs = [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) > 4096 or not 2 <= it["n"] <= 6:
        raise ValueError("item out of range")
    return ids


@torch.inference_mode()
def forward(rows, counts):
    lens = torch.tensor([len(r) for r in rows], device="cuda")
    width, short = int(lens.max()), int(lens.min())
    ids = torch.tensor([r + [tok.pad_token_id] * (width - len(r)) for r in rows], device="cuda")
    mask = (torch.arange(width, device="cuda")[None] < lens[:, None]).long()
    out = net(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=width - short + 1).logits
    z = out[torch.arange(len(rows), device="cuda"), lens - short][:, IDS].float()
    z[torch.arange(6, device="cuda")[None] >= torch.tensor(counts, device="cuda")[:, None]] = -torch.inf
    p = z.softmax(1)
    assert torch.isfinite(p).all()
    return [v[:n] for v, n in zip(p.tolist(), counts)]


def score(items):
    rows = [encode(it) for it in items]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    out = [None] * len(rows)
    with gpu:
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * len(rows[order[j]]) <= TOKENS_PER_BATCH:
                j += 1
            part = order[i:j]
            for k, p in zip(part, forward([rows[k] for k in part], [items[k]["n"] for k in part])):
                out[k] = p
            i = j
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        return hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {TOKEN}".encode())

    def do_GET(self):
        if not self.allowed():
            return self.reply(401, {})
        self.reply(200, {"model": NAME}) if self.path == "/health" else self.reply(404, {})

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.allowed() or size > 20_000_000:
            self.close_connection = True
            return self.reply(401 if size <= 20_000_000 else 413, {})
        body = self.rfile.read(size)
        if self.path != "/score":
            return self.reply(404, {})
        try:
            items = json.loads(body)["items"]
            assert 1 <= len(items) <= 1024
            t = time.monotonic()
            probs = score(items)
            print(f"{len(items)} items in {time.monotonic() - t:.2f}s", flush=True)
        except (ValueError, KeyError, TypeError, AssertionError) as e:
            return self.reply(400, {"error": type(e).__name__})
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return self.reply(503, {"error": "out of memory"})
        self.reply(200, {"probs": probs})

    def log_message(self, *a):
        pass


port = int(os.environ.get("PORT", "18090"))
print("ready", NAME, port, flush=True)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
