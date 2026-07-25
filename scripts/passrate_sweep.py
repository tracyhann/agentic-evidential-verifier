"""Pass-rate sweep for the Report-4 arms: re-run each arm on the SAME seeded k=16 sessions as the
F1 sweep, capture the predicted answer text per question, and score binary PASS three ways:
  - EM      : exact match (strict; penalizes aliases/number-format)
  - lenient : number-canonicalized + alias/containment binary match (debiased primary)
  - judge   : LLM yes/no semantic-equivalence grade (same 4B; self-judge caveat)
Abstention (no answer emitted) counts as a FAIL under every pass metric (standard agentic scoring).
Modes: --mode capture (one arm+seed -> jsonl of preds);  --mode score (pool all, report + paired boot).
"""
import argparse, glob, json, os, random, sys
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
OUT = os.path.join(ROOT, "runs_4b/passrate"); os.makedirs(OUT, exist_ok=True)
K, NS = 16, 18

# arm -> (protocol, ckpt-relative-path or None)
ARMS = {
    "compaction":     ("compacted", "runs_4b/compactionrl/policy_final.pt"),
    "belief_term_v2": ("belief",    "runs_4b/beliefrl_term_v2/policy_final.pt"),
    "belief_step_v2": ("belief",    "runs_4b/beliefrl_step_v2/policy_final.pt"),
    "edl_norl":       ("belief",    None),
    "summarize_only": ("compacted", None),
    "fifo":           ("single",    None),
}

_NUM = {"zero":"0","one":"1","two":"2","three":"3","four":"4","five":"5","six":"6",
        "seven":"7","eight":"8","nine":"9","ten":"10","eleven":"11","twelve":"12"}
def _canon(s):
    s = normalize_answer(s); return " ".join(_NUM.get(w, w) for w in s.split())
def lenient(pred, gold):
    if not pred: return 0.0
    p, g = _canon(pred), _canon(gold)
    if not p or not g: return 0.0
    if p == g: return 1.0
    pt, gt = set(p.split()), set(g.split())
    if pt and gt and (pt <= gt or gt <= pt): return 1.0
    return 0.0


def build_sessions(seed):
    data = [json.loads(l) for l in open(os.path.join(ROOT, "data/dev.jsonl"))]
    rng = random.Random(seed)
    pool = data[: K * NS]; rng.shuffle(pool)
    sess = [pool[i*K:(i+1)*K] for i in range(NS)]
    return [s for s in sess if len(s) == K]


def capture(arm, seed):
    protocol, ckpt = ARMS[arm]
    cfg = Config(); cfg.model_name = "Qwen/Qwen3-4B"; cfg.no_think = True
    cfg.compaction = protocol == "compacted"
    cfg.atomizer = "v2"
    tok = load_tokenizer(cfg.model_name)
    pol = load_policy(cfg.model_name, dtype=torch.bfloat16); pol.eval()
    if ckpt:
        pol.load_state_dict(torch.load(os.path.join(ROOT, ckpt), map_location="cpu",
                                       weights_only=True)["policy"], strict=False)
    searcher = DenseSearcher(load_corpus(os.path.join(ROOT, "data/corpus.jsonl")))
    sessions = build_sessions(seed)
    cap = []

    def wrap(orig, is_belief):
        def f(ep, *a, **k):
            cap.append({"arm": arm, "seed": seed, "sid": ep.sid, "pos": ep.qi,
                        "q": ep.questions[ep.qi]["question"],
                        "gold": ep.env.gold, "pred": ep.env.answer_text or ""})
            return orig(ep, *a, **k)
        return f

    if protocol == "belief":
        from compactionrl.session_belief import SessionBeliefEngine
        eng = SessionBeliefEngine(pol, tok, cfg, searcher, EDLCascade(conformal=cfg.edl_conformal))
        eng._finish = wrap(eng._finish, True)
    else:
        from compactionrl.session_rollout import SessionEngine
        eng = SessionEngine(pol, tok, cfg, searcher)
        eng._finish_question = wrap(eng._finish_question, False)

    torch.manual_seed(1234 + seed)
    for s in range(0, len(sessions), NS):
        eng.run(sessions[s:s+NS])
    path = f"{OUT}/{arm}_s{seed}.jsonl"
    with open(path, "w") as f:
        for r in cap: f.write(json.dumps(r) + "\n")
    print(f"[capture] {arm} s{seed}: {len(cap)} preds -> {path}", flush=True)


def score():
    cfg_name = "Qwen/Qwen3-4B"
    tok = load_tokenizer(cfg_name)
    pol = load_policy(cfg_name, dtype=torch.bfloat16); pol.eval()
    imend = tok.convert_tokens_to_ids("<|im_end|>")
    JS = ("You are grading short answers. Given the question, the reference (correct) answer, and a "
          "proposed answer, decide if the proposed answer is CORRECT (same meaning as the reference, "
          "allowing paraphrase/aliases/format). Reply with only 'yes' or 'no'.\n/no_think")

    @torch.inference_mode()
    def judge(rows):
        res = []
        prompts = []
        for r in rows:
            u = f"Question: {r['q']}\nReference answer: {r['gold']}\nProposed answer: {r['pred'] or '(no answer)'}\nCorrect?"
            m = f"<|im_start|>system\n{JS}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"
            prompts.append(tok.encode(m, add_special_tokens=False))
        for i in range(0, len(prompts), 64):
            chunk = prompts[i:i+64]; ml = max(len(p) for p in chunk)
            ids = torch.full((len(chunk), ml), imend, dtype=torch.long)
            att = torch.zeros((len(chunk), ml), dtype=torch.long)
            for j, p in enumerate(chunk):
                ids[j, ml-len(p):] = torch.tensor(p); att[j, ml-len(p):] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = pol.generate(ids.cuda(), attention_mask=att.cuda(), max_new_tokens=8,
                                   do_sample=False, pad_token_id=imend,
                                   eos_token_id=[imend, tok.eos_token_id])
            for j in range(len(chunk)):
                t = tok.decode(out[j, ml:], skip_special_tokens=True).lower()
                res.append(1.0 if "yes" in t else 0.0)
        return res

    arms = {}
    for arm in ARMS:
        rows = []
        for f in sorted(glob.glob(f"{OUT}/{arm}_s*.jsonl")):
            rows += [json.loads(l) for l in open(f)]
        if not rows: continue
        jr = judge(rows)
        for r, j in zip(rows, jr):
            r["em"] = em_score(r["pred"], r["gold"]); r["f1"] = f1_score(r["pred"], r["gold"])
            r["len"] = lenient(r["pred"], r["gold"]); r["judge"] = j
            r["answered"] = 1.0 if r["pred"] else 0.0
        arms[arm] = rows
        json.dump(rows, open(f"{OUT}/{arm}_scored.json", "w"))

    def boot(v, it=5000):
        if not v: return 0,0,0
        n=len(v); m=sum(v)/n
        bs=sorted(sum(v[random.randrange(n)] for _ in range(n))/n for _ in range(it))
        return m*100, bs[int(.025*it)]*100, bs[int(.975*it)]*100

    print("\n=== PASS RATE (abstention = fail; all seeds pooled; x100) ===")
    print(f'{"arm":16} {"n":>4} {"answ%":>6} {"EM":>6} {"LENIENT":>16} {"JUDGE":>16}')
    order = ["belief_term_v2","compaction","belief_step_v2","edl_norl","summarize_only","fifo"]
    for arm in order:
        if arm not in arms: continue
        r = arms[arm]; n=len(r)
        ans = sum(x["answered"] for x in r)/n*100
        em  = sum(x["em"] for x in r)/n*100
        lm,llo,lhi = boot([x["len"] for x in r]); jm,jlo,jhi = boot([x["judge"] for x in r])
        print(f'{arm:16} {n:4d} {ans:5.0f} {em:6.1f}  {lm:5.1f}[{llo:4.1f},{lhi:4.1f}]  {jm:5.1f}[{jlo:4.1f},{jhi:4.1f}]')

    print("\n=== PAIRED pass-rate delta vs compaction (matched seed+session+pos; x100) ===")
    base = {(x["seed"],x["sid"],x["pos"]):x for x in arms.get("compaction",[])}
    for arm in order:
        if arm=="compaction" or arm not in arms: continue
        a={(x["seed"],x["sid"],x["pos"]):x for x in arms[arm]}
        keys=set(base)&set(a)
        parts=[]
        for m in ("len","judge","em"):
            d=[a[k][m]-base[k][m] for k in keys]; mm,lo,hi=boot([x/100 for x in [y*100 for y in d]])
            # boot expects fraction list; d already in {-1,0,1}; pass directly
            mm,lo,hi=boot(d)
            sig="SIG" if (lo>0 or hi<0) else "n.s."
            parts.append(f"{m}:{mm:+5.1f}[{lo:+5.1f},{hi:+5.1f}]{sig:>4}")
        print(f'  {arm:16} (n={len(keys):4d})  ' + "  ".join(parts))

    print("\n=== deep-band (pos 8-15) paired lenient-pass delta vs compaction ===")
    for arm in order:
        if arm=="compaction" or arm not in arms: continue
        a={(x["seed"],x["sid"],x["pos"]):x for x in arms[arm]}
        keys=[k for k in (set(base)&set(a)) if k[2]>=8]
        d=[a[k]["len"]-base[k]["len"] for k in keys]; mm,lo,hi=boot(d)
        sig="SIG" if (lo>0 or hi<0) else "n.s."
        print(f'  {arm:16} (n={len(keys):4d})  lenient:{mm:+5.1f}[{lo:+5.1f},{hi:+5.1f}]{sig:>4}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["capture","score"], required=True)
    ap.add_argument("--arm", choices=list(ARMS)); ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    if args.mode == "capture":
        capture(args.arm, args.seed)
    else:
        score()

if __name__ == "__main__":
    main()
