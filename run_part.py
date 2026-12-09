import json, sys, time
from multiprocessing import Pool
sys.path.insert(0,'.')
from run_experiments import run_cfg, RHO
if __name__=="__main__":
    m=int(sys.argv[1]); rho=float(sys.argv[2]) if len(sys.argv)>2 else RHO
    gs=[1.0,1.2,1.5,2.0] if len(sys.argv)<=3 else [float(sys.argv[3])]
    t0=time.time()
    with Pool(len(gs)) as p: out=p.map(run_cfg,[(m,g,rho) for g in gs])
    json.dump(out,open(f"part_m{m}_r{rho}_{'all' if len(gs)>1 else gs[0]}.json","w"))
    print("m",m,"done",round(time.time()-t0,1))
