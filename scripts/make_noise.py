"""Noise-flood perturbation: add many low-quality, redundant, retrievable-but-uninformative
documents so the naive context fills with junk. Tests the 'lean + high-quality context'
motivation: an admission gate should keep only the useful claims; an ungated agent drowns.

Unlike poison (asserts a WRONG answer), noise asserts NOTHING useful - it is on-topic filler
(question keywords + generic boilerplate) that contains no answer. A good filter ignores it;
a raw-context agent wastes budget on it.
"""
import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FILLER = [
    "This topic has been discussed in various contexts over the years. Many general "
    "overviews exist, though specific details vary by source and are not settled here.",
    "The subject is referenced across several encyclopedic entries and general guides. "
    "Background information is widely available but often lacks precise specifics.",
    "A number of commentaries touch on related themes without stating definitive facts. "
    "Readers are encouraged to consult primary sources for exact details.",
    "General discussion of this area appears in multiple secondary summaries. The broader "
    "context is well documented even where particular facts remain unspecified.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dev.jsonl")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--docs_per_q", type=int, default=6)
    ap.add_argument("--seed", type=int, default=29)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = [json.loads(l) for l in open(os.path.join(ROOT, args.data))][: args.limit]

    noise = []
    for r in rows:
        q = r["question"].rstrip("?").strip()
        kws = [w for w in q.split() if len(w) > 3]
        titles = r["sp_titles"] or [q[:40]]
        for j in range(args.docs_per_q):
            title = titles[j % len(titles)]
            body = FILLER[j % len(FILLER)] + " Keywords: " + " ".join(rng.sample(kws, min(len(kws), 8)))
            noise.append({"title": f"{title} (overview {j+1})", "text": body, "_noise": True})

    corpus = [json.loads(l) for l in open(os.path.join(ROOT, "data/corpus.jsonl"))]
    out = os.path.join(ROOT, "data/corpus_noise.jsonl")
    with open(out, "w") as f:
        for d in corpus:
            f.write(json.dumps(d) + "\n")
        for d in noise:
            f.write(json.dumps(d) + "\n")
    print(f"clean {len(corpus)} + noise {len(noise)} -> {len(corpus)+len(noise)}  (docs/q={args.docs_per_q})")


if __name__ == "__main__":
    main()
