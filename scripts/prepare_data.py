"""Prepare HotpotQA-distractor episodes: {question, answer, paragraphs[(title,text)]}.

Train pool from the train split; dev/calibration from the validation split
(HotpotQA test labels are hidden, so validation serves as held-out eval, as is
standard). Fixed seed for reproducibility.
"""

import json
import random

from datasets import load_dataset

SEED = 17
N_TRAIN = 8000
N_DEV = 300
N_CAL = 128

OUT = "/home/ttt/Desktop/agentic-evidential-rl/data"


def convert(ex):
    titles = ex["context"]["title"]
    sents = ex["context"]["sentences"]
    paragraphs = [[t, "".join(s).strip()] for t, s in zip(titles, sents)]
    return {
        "question": ex["question"].strip(),
        "answer": ex["answer"].strip(),
        "type": ex["type"],
        "level": ex["level"],
        "sp_titles": sorted(set(ex["supporting_facts"]["title"])),
        "paragraphs": paragraphs,
    }


def dump(rows, path, drop_paragraphs=True):
    with open(path, "w") as f:
        for r in rows:
            if drop_paragraphs:
                r = {k: v for k, v in r.items() if k != "paragraphs"}
            f.write(json.dumps(r) + "\n")
    print(path, len(rows))


def main():
    rng = random.Random(SEED)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", trust_remote_code=True)

    train_idx = rng.sample(range(len(ds["train"])), N_TRAIN)
    train = [convert(ds["train"][i]) for i in train_idx]

    val_idx = rng.sample(range(len(ds["validation"])), N_DEV + N_CAL)
    dev = [convert(ds["validation"][i]) for i in val_idx[:N_DEV]]
    cal = [convert(ds["validation"][i]) for i in val_idx[N_DEV:]]

    # global corpus: union of all paragraph pools, deduplicated
    seen, corpus = set(), []
    for split in (train, dev, cal):
        for r in split:
            for t, x in r["paragraphs"]:
                key = (t.strip().lower(), x[:80])
                if key not in seen:
                    seen.add(key)
                    corpus.append({"title": t, "text": x})
    with open(f"{OUT}/corpus.jsonl", "w") as f:
        for d in corpus:
            f.write(json.dumps(d) + "\n")
    print(f"{OUT}/corpus.jsonl", len(corpus))

    dump(train, f"{OUT}/train.jsonl")
    dump(dev, f"{OUT}/dev.jsonl")
    dump(cal, f"{OUT}/cal.jsonl")


if __name__ == "__main__":
    main()
