"""Debias the metric: re-run headline arms capturing predictions, then score with
(1) deterministic lenient match (number-normalized + alias/containment) and
(2) an LLM judge (same 4B; self-judge caveat flagged), alongside F1/EM.
Verify whether belief > compaction (k=8) survives a less-biased metric.
"""
import json, os, re, sys, random
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compactionrl.config import Config
from compactionrl.models import load_policy, load_tokenizer
from compactionrl.retrieval import load_corpus
from compactionrl.dense_retrieval import DenseSearcher
from compactionrl.edl import EDLCascade
from compactionrl.env import f1_score, em_score, normalize_answer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRL = "runs_4b/beliefrl_step/policy_final.pt"
OUT = os.path.join(ROOT, "runs_4b/judge"); os.makedirs(OUT, exist_ok=True)

_NUM = {"zero":"0","one":"1","two":"2","three":"3","four":"4","five":"5","six":"6",
        "seven":"7","eight":"8","nine":"9","ten":"10","eleven":"11","twelve":"12"}
def _canon(s):
    s = normalize_answer(s)
    return " ".join(_NUM.get(w, w) for w in s.split())
def lenient(pred, gold):
    if not pred: return 0.0
    p, g = _canon(pred), _canon(gold)
    if not p or not g: return 0.0
    if p == g: return 1.0
    pt, gt = set(p.split()), set(g.split())
    # alias/containment: one side's tokens subset the other (>=1 shared content token)
    if pt and gt and (pt <= gt or gt <= pt): return 1.0
    return 0.0

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["capture", "judge"], required=True)
    ap.add_argument("--arm"); ap.add_argument("--k", type=int); ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    cfg = Config(); cfg.model_name = "Qwen/Qwen3-4B"; cfg.no_think = True
    tok = load_tokenizer(cfg.model_name)
    pol = load_policy(cfg.model_name, dtype=torch.bfloat16); pol.eval()
    pol.load_state_dict(torch.load(os.path.join(ROOT, BRL), map_location="cpu", weights_only=True)["policy"], strict=False)

    if args.mode == "capture":
        searcher = DenseSearcher(load_corpus(os.path.join(ROOT, "data/corpus.jsonl")))
        data = [json.loads(l) for l in open(os.path.join(ROOT, "data/dev.jsonl"))]
        rng = random.Random(args.seed)
        n = 37 if args.k == 8 else 25
        pool = data[: args.k * n]; rng.shuffle(pool)
        sessions = [pool[i*args.k:(i+1)*args.k] for i in range(n)]
        cap = []
        def wrap(orig, get):
            def f(ep, *a, **k):
                q = ep.questions[ep.qi]["question"]; g = ep.questions[ep.qi]["answer"]
                cap.append({"sid": get(ep), "pos": ep.qi, "q": q, "gold": g,
                            "pred": ep.env.answer_text or ""})
                return orig(ep, *a, **k)
            return f
        if args.arm == "compaction":
            from compactionrl.session_rollout import SessionEngine
            eng = SessionEngine(pol, tok, cfg, searcher)
            eng._finish_question = wrap(eng._finish_question, lambda e: e.sid)
        elif args.arm == "belief":
            from compactionrl.session_belief import SessionBeliefEngine
            eng = SessionBeliefEngine(pol, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal))
            eng._finish = wrap(eng._finish, lambda e: e.sid)
        elif args.arm == "m2":
            from compactionrl.session_memory import SessionMemoryEngine
            eng = SessionMemoryEngine(pol, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal), mem_mode="m2")
            eng._finish = wrap(eng._finish, lambda e: e.sid)
        torch.manual_seed(1234 + args.seed)
        b = 25
        for s in range(0, len(sessions), b):
            eng.run(sessions[s:s+b])
        path = f"{OUT}/{args.arm}_k{args.k}_s{args.seed}.jsonl"
        with open(path, "w") as f:
            for r in cap: f.write(json.dumps(r) + "\n")
        print(f"[capture] {args.arm} k{args.k} s{args.seed}: {len(cap)} preds -> {path}", flush=True)

    else:  # judge
        import glob
        JS = ("You are grading short answers. Given the question, the reference (correct) answer, "
              "and a proposed answer, decide if the proposed answer is CORRECT (same meaning as the "
              "reference, allowing paraphrase/aliases/format). Reply with only 'yes' or 'no'.\n/no_think")
        imend = tok.convert_tokens_to_ids("<|im_end|>")
        @torch.inference_mode()
        def judge_batch(rows):
            prompts = []
            for r in rows:
                u = f"Question: {r['q']}\nReference answer: {r['gold']}\nProposed answer: {r['pred'] or '(no answer)'}\nCorrect?"
                m = f"<|im_start|>system\n{JS}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"
                prompts.append(tok.encode(m, add_special_tokens=False))
            res = []
            for i in range(0, len(prompts), 64):
                chunk = prompts[i:i+64]; ml = max(len(p) for p in chunk)
                ids = torch.full((len(chunk), ml), imend, dtype=torch.long)
                att = torch.zeros((len(chunk), ml), dtype=torch.long)
                for j, p in enumerate(chunk):
                    ids[j, ml-len(p):] = torch.tensor(p); att[j, ml-len(p):] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = pol.generate(ids.cuda(), attention_mask=att.cuda(), max_new_tokens=8,
                                       do_sample=False, pad_token_id=imend, eos_token_id=[imend, tok.eos_token_id])
                for j in range(len(chunk)):
                    t = tok.decode(out[j, ml:], skip_special_tokens=True).lower()
                    res.append(1.0 if "yes" in t else 0.0)
            return res
        arms = {}
        for arm in ("compaction", "belief", "m2"):
            for k in (8, 12):
                rows = []
                for f in glob.glob(f"{OUT}/{arm}_k{k}_s*.jsonl"):
                    rows += [json.loads(l) for l in open(f)]
                if not rows: continue
                jr = judge_batch(rows)
                for r, j in zip(rows, jr):
                    r["f1"] = f1_score(r["pred"], r["gold"]); r["em"] = em_score(r["pred"], r["gold"])
                    r["len"] = lenient(r["pred"], r["gold"]); r["judge"] = j
                arms[(arm, k)] = rows
                with open(f"{OUT}/{arm}_k{k}_scored.json", "w") as f: json.dump(rows, f)
        # report
        def boot(v, it=3000):
            m=sum(v)/len(v); bs=sorted(sum(v[random.randrange(len(v))] for _ in v)/len(v) for _ in range(it)); return m*100,bs[int(.025*it)]*100,bs[int(.975*it)]*100
        print("\narm/k    F1    EM   LENIENT  JUDGE   (x100)")
        for (arm,k), rows in sorted(arms.items()):
            print(f"  {arm:11} k{k}  " + "  ".join(f"{sum(r[m] for r in rows)/len(rows)*100:4.1f}" for m in ("f1","em","len","judge")))
        print("\nPaired belief-compaction (same session+pos):")
        for k in (8,12):
            if ("belief",k) in arms and ("compaction",k) in arms:
                B={(r["sid"],r["pos"]):r for r in arms[("belief",k)]}; C={(r["sid"],r["pos"]):r for r in arms[("compaction",k)]}
                keys=set(B)&set(C)
                for m in ("f1","em","len","judge"):
                    d=[(B[x][m]-C[x][m])*100 for x in keys]; mm,lo,hi=boot([x/100 for x in d])
                    print(f"  k={k} {m:6}: {mm:+5.1f} [{lo:+5.1f},{hi:+5.1f}] {'SIG' if(lo>0 or hi<0) else 'n.s.'}")

if __name__ == "__main__":
    main()
