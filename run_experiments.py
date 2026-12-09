"""Runs the full multi-seed, contention-aware evaluation. Output: results.json"""
import json, sys, time
from multiprocessing import Pool
sys.path.insert(0, '.')
from asa_sim import *

SCHEDS = ["edf", "crit", "dq", "asa", "asa_norsm", "asa_nots", "asa_nofast"]
MS = [2, 4, 8]; GAMMAS = [1.0, 1.2, 1.5, 2.0]
RHO = 0.65; NTASK = 1000; NSEEDS = 30

def run_cfg(args):
    m, g, rho = args
    dq = train_dq(m, g, rho)                      # trained on seeds 1000+ (disjoint from test seeds 0..29)
    res = {s: [] for s in SCHEDS}
    for seed in range(NSEEDS):
        tasks = gen_tasks(seed, NTASK, m, rho)    # identical arrival sequence for every scheduler (CRN)
        for s in SCHEDS:
            o, _ = simulate(tasks, m, g, s, seed=seed, dq=dq if s == "dq" else None)
            res[s].append({k: float(v) for k, v in o.items()})
    return dict(m=m, gamma=g, rho=rho, res=res)

if __name__ == "__main__":
    t0 = time.time()
    cfgs = [(m, g, RHO) for m in MS for g in GAMMAS]
    cfgs += [(4, 1.5, 0.55), (4, 1.5, 0.75)]       # load-sensitivity check
    with Pool(min(8, len(cfgs))) as p:
        out = p.map(run_cfg, cfgs)
    json.dump(dict(ntask=NTASK, nseeds=NSEEDS, results=out), open("results.json", "w"))
    print("done", round(time.time() - t0, 1), "s")
