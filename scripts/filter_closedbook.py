"""Build closed-book-hard splits: keep only questions the base policy cannot
answer from parametric memory (max token-F1 over 2 samples <= 0.2).

Rationale (replication design, v5): HotpotQA is partially memorized by
Qwen2.5-1.5B; without this filter, RL collapses to closed-book answering and
escapes the long-horizon/compaction regime the paper studies. Filtering makes
evidence processing the only path to reward, as in the paper's coding tasks.

Outputs: data/train.jsonl, data/dev.jsonl, data/cal.jsonl, data/corpus.jsonl
(global dedup'd paragraph corpus over the kept episodes).
"""

import json
import os
import random
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compactionrl.config import Config
from compactionrl.env import f1_score
from compactionrl.models import load_policy, load_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 17
N_TRAIN_CAND, N_VAL_CAND = 13000, 900
N_TRAIN, N_DEV, N_CAL = 8000, 300, 128
THRESH = 0.2
BATCH = 384
MAX_NEW = 32

SYS = ("Answer the question directly from your general knowledge. "
       "Reply with only <answer>short answer</answer>.")


def convert(ex):
    titles = ex["context"]["title"]
    sents = ex["context"]["sentences"]
    return {
        "question": ex["question"].strip(),
        "answer": ex["answer"].strip(),
        "type": ex["type"],
        "level": ex["level"],
        "sp_titles": sorted(set(ex["supporting_facts"]["title"])),
        "paragraphs": [[t, "".join(s).strip()] for t, s in zip(titles, sents)],
    }


@torch.inference_mode()
def closedbook_scores(policy, tok, rows):
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    prompts = [
        tok.encode(
            f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n"
            f"Question: {r['question']}<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        for r in rows
    ]
    scores = [0.0] * len(rows)
    import re
    ans_re = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    for sample in range(2):
        torch.manual_seed(1000 + sample)
        for s in range(0, len(prompts), BATCH):
            chunk = prompts[s: s + BATCH]
            maxlen = max(len(p) for p in chunk)
            ids = torch.full((len(chunk), maxlen), im_end, dtype=torch.long)
            attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
            for i, p in enumerate(chunk):
                ids[i, maxlen - len(p):] = torch.tensor(p)
                attn[i, maxlen - len(p):] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = policy.generate(
                    input_ids=ids.cuda(), attention_mask=attn.cuda(),
                    max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7,
                    top_p=1.0, top_k=0, pad_token_id=im_end,
                    eos_token_id=[im_end, tok.eos_token_id],
                )
            for i in range(len(chunk)):
                text = tok.decode(out[i, maxlen:], skip_special_tokens=True)
                m = ans_re.search(text)
                pred = m.group(1).strip() if m else text.strip()
                scores[s + i] = max(scores[s + i], f1_score(pred, rows[s + i]["answer"]))
            if (s // BATCH) % 10 == 0:
                print(f"  sample {sample} batch {s // BATCH}/{len(prompts) // BATCH}", flush=True)
    return scores


def main():
    rng = random.Random(SEED)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", trust_remote_code=True)
    train_idx = rng.sample(range(len(ds["train"])), N_TRAIN_CAND)
    val_idx = rng.sample(range(len(ds["validation"])), N_VAL_CAND)
    train_c = [convert(ds["train"][i]) for i in train_idx]
    val_c = [convert(ds["validation"][i]) for i in val_idx]

    cfg = Config()
    tok = load_tokenizer(cfg.model_name)
    policy = load_policy(cfg.model_name)
    policy.eval()

    t0 = time.time()
    print("[closed-book] scoring train candidates...", flush=True)
    ts = closedbook_scores(policy, tok, train_c)
    print("[closed-book] scoring val candidates...", flush=True)
    vs = closedbook_scores(policy, tok, val_c)
    print(f"[closed-book] scoring done in {time.time() - t0:.0f}s", flush=True)

    train_hard = [r for r, s in zip(train_c, ts) if s <= THRESH][:N_TRAIN]
    val_hard = [r for r, s in zip(val_c, vs) if s <= THRESH]
    dev, cal = val_hard[:N_DEV], val_hard[N_DEV: N_DEV + N_CAL]
    print(f"retention: train {len([s for s in ts if s <= THRESH])}/{len(ts)} "
          f"val {len(val_hard)}/{len(vs)}; kept train={len(train_hard)} dev={len(dev)} cal={len(cal)}")

    seen, corpus = set(), []
    for split in (train_hard, dev, cal):
        for r in split:
            for t, x in r["paragraphs"]:
                key = (t.strip().lower(), x[:80])
                if key not in seen:
                    seen.add(key)
                    corpus.append({"title": t, "text": x})
    with open(f"{ROOT}/data/corpus.jsonl", "w") as f:
        for d in corpus:
            f.write(json.dumps(d) + "\n")
    print("corpus:", len(corpus))

    for rows, name in ((train_hard, "train"), (dev, "dev"), (cal, "cal")):
        with open(f"{ROOT}/data/{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({k: v for k, v in r.items() if k != "paragraphs"}) + "\n")
        print(name, len(rows))


if __name__ == "__main__":
    main()
