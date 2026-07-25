import json, glob, random, os
def recs(d,arm,k):
    r=[]
    for f in glob.glob(f"runs_4b/{d}/{arm}_k{k}_s*.json"):
        try: r+=json.load(open(f))["records"]
        except: pass
    return r
def boot(v,it=3000):
    if not v: return (0,0,0)
    m=sum(v)/len(v); bs=sorted(sum(v[random.randrange(len(v))] for _ in v)/len(v) for _ in range(it))
    return m,bs[int(.025*it)],bs[int(.975*it)]
def overall(d,arm,k):
    r=recs(d,arm,k); v=[x[2]*100 for x in r]; return boot(v),len(r)
print("BM25 (memexp) vs DENSE overall F1 [95% CI]:")
for k in (8,12):
    print(f"\n=== k={k} ===")
    for arm in ("compaction","belief","m1","m2"):
        (bm,bl,bh),nb=overall("memexp",arm,k); (dm,dl,dh),nd=overall("dense",arm,k)
        d=f"{dm:5.1f} [{dl:4.1f},{dh:4.1f}]" if nd else "  (pending)"
        print(f"  {arm:11} BM25 {bm:5.1f} [{bl:4.1f},{bh:4.1f}]  ->  DENSE {d}  (dF1 {dm-bm:+.1f})" if nd else f"  {arm:11} BM25 {bm:5.1f}  DENSE pending")
# paired belief vs compaction under dense
def paired(d,a,b,k):
    diffs=[]
    for s in (0,1):
        ra={(x[0],x[1]):x[2] for x in (json.load(open(f)).get("records",[]) if os.path.exists(f:=f"runs_4b/{d}/{a}_k{k}_s{s}.json") else [])}
        rb={(x[0],x[1]):x[2] for x in (json.load(open(f)).get("records",[]) if os.path.exists(f:=f"runs_4b/{d}/{b}_k{k}_s{s}.json") else [])}
        for key in set(ra)&set(rb): diffs.append((ra[key]-rb[key])*100)
    return diffs
print("\nDENSE paired belief-compaction:")
for k in (8,12):
    dd=paired("dense","belief","compaction",k)
    if dd: m,lo,hi=boot(dd); print(f"  k={k}: {m:+.1f} [{lo:+.1f},{hi:+.1f}] {'SIG' if(lo>0 or hi<0) else 'n.s.'} (n={len(dd)})")
