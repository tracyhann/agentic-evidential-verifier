import json, glob, os, random, sys
R="runs_4b/memexp"
def load_records(arm, k):
    recs=[]
    for f in glob.glob(f"{R}/{arm}_k{k}_s*.json"):
        j=json.load(open(f))
        recs += j.get("records",[])   # [session,pos,f1,em,answered]
    return recs
def boot_ci(vals, it=2000):
    if not vals: return (0,0,0)
    m=sum(vals)/len(vals); bs=[]
    for _ in range(it):
        s=[vals[random.randrange(len(vals))] for _ in range(len(vals))]
        bs.append(sum(s)/len(s))
    bs.sort(); return m, bs[int(0.025*it)], bs[int(0.975*it)]
def third(recs, k, which):
    ps=sorted(set(r[1] for r in recs)); cut=max(1,len(ps)//3)
    sel=set(ps[:cut]) if which=="early" else set(ps[-cut:])
    return [r[2]*100 for r in recs if r[1] in sel]
arms=["compaction","belief","oracle","m1","m2","hybrid"]
for k in (8,12):
    print(f"\n=== k={k} (early / late third F1, mean [95% CI], bootstrap) ===")
    for a in arms:
        recs=load_records(a,k)
        if not recs: continue
        em,el,eh=boot_ci(third(recs,k,"early")); lm,ll,lh=boot_ci(third(recs,k,"late"))
        allf=[r[2]*100 for r in recs]; om=sum(allf)/len(allf)
        print(f"  {a:11} early {em:5.1f} [{el:4.1f},{eh:4.1f}]  late {lm:5.1f} [{ll:4.1f},{lh:4.1f}]  overall {om:5.1f}  (n={len(recs)})")
