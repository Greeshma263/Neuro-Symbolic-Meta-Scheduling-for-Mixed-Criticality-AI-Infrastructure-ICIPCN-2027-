import json, glob, numpy as np
from scipy.stats import wilcoxon
rng = np.random.RandomState(0)
def boot(x, B=10000):
    x = np.asarray(x); i = rng.randint(0, len(x), (B, len(x))); mm = x[i].mean(1)
    return np.percentile(mm, [2.5, 97.5])
def cliff(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return (np.sum(a[:, None] > b[None, :]) - np.sum(a[:, None] < b[None, :])) / (len(a) * len(b))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for r, i in enumerate(o):
        run = max(run, (n - r) * p[i]); adj[i] = min(1, run)
    return adj
def wil(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0): return 1.0
    return wilcoxon(a, b, zero_method="wilcox").pvalue
cfgs = []
for f in sorted(glob.glob("part_*.json")): cfgs += json.load(open(f))
M = {}   # (m,g,rho) -> sched -> metric -> array
for c in cfgs:
    M[(c["m"], c["gamma"], c["rho"])] = {s: {k: np.array([r[k] for r in v]) for k in v[0]} for s, v in c["res"].items()}
S = {}   # summary
BASE = ["edf", "crit", "dq"]; ABL = ["asa_norsm", "asa_nots", "asa_nofast"]
for key, R in sorted(M.items()):
    d = {}
    for s in R:
        d[s] = {k: (float(R[s][k].mean()), *map(float, boot(R[s][k]))) for k in ["hi_met", "hi_p99", "lo_met", "thr", "all_met"]}
        d[s]["rej_rate"] = float(R[s]["rej_rate"].mean()); d[s]["cb"] = float(R[s]["cb"].mean())
    tests = []; names = []
    for b in BASE + ABL:
        for met in ["hi_met", "hi_p99"]:
            tests.append(wil(R["asa"][met], R[b][met])); names.append((b, met))
    adj = holm(tests)
    d["tests"] = {f"{b}|{met}": dict(p=float(p), padj=float(pa), cliff=float(cliff(R["asa"][met], R[b][met])),
                   diff=float(R["asa"][met].mean() - R[b][met].mean())) for (b, met), p, pa in zip(names, tests, adj)}
    S[f"{key[0]}|{key[1]}|{key[2]}"] = d
json.dump(S, open("summary.json", "w"), indent=1)
# ---- console report
nm = {"edf": "EDF", "crit": "CritEDF", "dq": "DblQ", "asa": "ASA+", "asa_norsm": "-RSM", "asa_nots": "-TS", "asa_nofast": "-Fast"}
for k, d in S.items():
    print(k, " | ".join(f"{nm[s]} {d[s]['hi_met'][0]:.1f}[{d[s]['hi_met'][1]:.1f},{d[s]['hi_met'][2]:.1f}] p99={d[s]['hi_p99'][0]:.0f}" for s in nm))
    print("   rej", round(d["asa"]["rej_rate"], 4), "cb", round(d["asa"]["cb"], 2), "LO met asa/crit/edf", round(d["asa"]["lo_met"][0], 1), round(d["crit"]["lo_met"][0], 1), round(d["edf"]["lo_met"][0], 1), "thr", round(d["asa"]["thr"][0], 1), round(d["crit"]["thr"][0], 1))
    print("   tests:", {k2: (round(v["diff"], 2), round(v["padj"], 4), round(v["cliff"], 2)) for k2, v in d["tests"].items() if k2.endswith("hi_met")})
