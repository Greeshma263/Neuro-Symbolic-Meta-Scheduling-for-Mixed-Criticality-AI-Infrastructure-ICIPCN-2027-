"""
Discrete-event simulator for the ASA+ feasibility study (multi-device, contention-aware).

Models: m non-preemptive devices (GPU-like), tasks made of non-preemptive segments,
contention factor gamma on co-located segments, LLM requests with a prefill segment and
iteration-bounded decode chunks, execution-time overruns, and four workload classes.

Schedulers: Static EDF, Static Crit-EDF, Double-Q (tabular, trained), ASA+ (fast path +
Thompson-sampling expert selection + RSM feasibility gate + AMC mode + circuit breaker) and
three ablations.  NOT modelled: real GPU kernels, learned MLP/transformer routers, PPO,
deep DDQN, HWP inference, gang scheduling, interconnect topology.
"""
import heapq, math, random
import numpy as np

HI, LO = 1, 0
CLASSES = ["interactive", "llm", "train", "batch"]
MIX = [0.30, 0.35, 0.20, 0.15]
CHUNK = 32            # decode iterations per non-preemptive decode segment
TOK_MS = 0.08         # decode time per token (ms)
MARGIN = 0.25         # RSM budget inflation (covers +-20% jitter)
P_OVER = 0.05         # probability a segment overruns its estimate
HOLD_MS = 20.0        # AMC HI-mode hold time

# ------------------------------------------------------------------ workload
def gen_tasks(seed, n, m, rho):
    r = np.random.RandomState(seed)
    tasks = []
    # mean nominal service per task (ms) -> arrival rate for target nominal utilisation rho
    mean_service = 39.5 * 0.55 + 0.0   # tuned constant below by measuring; recomputed after sampling
    # sample classes and segment structure first, then set arrival rate from realised mean service
    cls = r.choice(4, size=n, p=MIX)
    for i in range(n):
        c = cls[i]
        if c == 0:
            est = [max(0.5, r.lognormal(math.log(2.8), 0.35))]
            crit, k = HI, r.uniform(3, 6)
        elif c == 1:
            ptok = float(np.clip(r.lognormal(math.log(300), 0.6), 16, 3000))
            otok = int(np.clip(r.lognormal(math.log(120), 0.7), 8, 600))
            pre = 1.0 + 0.015 * ptok
            chunks = []
            left = otok
            while left > 0:
                t = min(CHUNK, left); chunks.append(t * TOK_MS); left -= t
            est = [pre] + chunks
            crit, k = HI, r.uniform(3.5, 6)
        elif c == 2:
            nseg = r.randint(8, 17); est = list(r.uniform(5, 10, nseg)); crit, k = LO, r.uniform(8, 15)
        else:
            nseg = r.randint(6, 11); est = list(r.uniform(3, 7, nseg)); crit, k = LO, r.uniform(10, 20)
        # actual nominal execution (jitter +-20%, 5% overrun x1.5-2.5), fixed across schedulers (CRN)
        act = []
        for e in est:
            a = e * (1 + r.uniform(-0.2, 0.2))
            if r.rand() < P_OVER: a *= r.uniform(1.5, 2.5)
            act.append(a)
        # scheduler-visible estimate: LLM decode length is predicted with lognormal(0,0.25) error
        pred = list(est)
        if c == 1:
            noise = r.lognormal(0, 0.25)
            ptot = int(max(8, round(otok * noise))); pc = []; left = ptot
            while left > 0:
                t = min(CHUNK, left); pc.append(t * TOK_MS); left -= t
            pred = [est[0]] + pc
        tasks.append(dict(cls=c, crit=crit, est=est, act=act, pred=pred, k=k))
    ms = float(np.mean([sum(t["est"]) for t in tasks]))
    lam = rho * m / ms
    arr = np.cumsum(r.exponential(1.0 / lam, n))
    for t, a in zip(tasks, arr):
        t["arr"] = float(a); t["dl"] = float(a + t["k"] * sum(t["est"]))
    return tasks

# ------------------------------------------------------------------ experts
def laxity(s, now): return s["dl"] - now - s["rem_pred"]
def e_edf(R, now):   return min(range(len(R)), key=lambda i: (R[i]["dl"], R[i]["rdy"]))
def e_crit(R, now):  return min(range(len(R)), key=lambda i: (-R[i]["crit"], R[i]["dl"]))
def e_llf(R, now):   return min(range(len(R)), key=lambda i: (laxity(R[i], now), R[i]["dl"]))
def e_sjf(R, now):   return min(range(len(R)), key=lambda i: (R[i]["pred"], R[i]["dl"]))
EXPERTS = [e_edf, e_crit, e_llf, e_sjf]

# ------------------------------------------------------------------ state features for Double-Q
def dq_state(R, now, nbusy, m):
    q = len(R); qb = 0 if q <= 1 else 1 if q <= 3 else 2 if q <= 8 else 3 if q <= 16 else 4
    hl = [laxity(s, now) for s in R if s["crit"] == HI]
    ub = 0 if not hl else 1 if min(hl) < 0 else 2 if min(hl) < 10 else 3
    bb = 0 if nbusy < m / 2 else 1 if nbusy < m - 1 else 2
    return (qb, ub, bb)

class DoubleQ:
    def __init__(self, seed=0):
        self.A = np.zeros((5, 4, 3, 4)); self.B = np.zeros((5, 4, 3, 4))
        self.rng = random.Random(seed)
    def act(self, s, eps):
        if self.rng.random() < eps: return self.rng.randrange(4)
        q = self.A[s] + self.B[s]; return int(np.argmax(q))
    def update(self, s, a, r, s2, alpha=0.1, g=0.95):
        if self.rng.random() < 0.5:
            a2 = int(np.argmax(self.A[s2])); tgt = r + g * self.B[s2][a2]; self.A[s][a] += alpha * (tgt - self.A[s][a])
        else:
            a2 = int(np.argmax(self.B[s2])); tgt = r + g * self.A[s2][a2]; self.B[s][a] += alpha * (tgt - self.B[s][a])

# ------------------------------------------------------------------ simulator
def simulate(tasks, m, gamma, sched, seed=0, dq=None, eps=0.0, train=False):
    """sched in: edf, crit, dq, asa, asa_norsm, asa_nots, asa_nofast"""
    rng = random.Random(10_000 + seed)
    n = len(tasks)
    busy = [0.0] * m                      # busy-until per device
    running = [None] * m
    ready = []                            # ready segments
    ev = []                               # completion events (time, dev)
    done = [None] * n; started_first = [None] * n
    ai = 0; t = 0.0
    mode_hi_until = -1.0
    # ASA+ state
    alpha = [1.0] * 4; beta = [1.0] * 4
    consec = 0; safe_left = 0
    stat = dict(dec=0, rej=0, cb=0, hi_mode=0, fast=0, arm=[0] * 4)
    # Double-Q bookkeeping
    last = None; miss_hi_new = 0; miss_lo_new = 0
    seg_arm = {}                          # task -> list of arms used
    use_asa = sched.startswith("asa")
    use_rsm = sched in ("asa", "asa_nots", "asa_nofast")
    use_ts = sched in ("asa", "asa_norsm", "asa_nofast")
    use_fast = sched in ("asa", "asa_norsm", "asa_nots")

    def release(ti, si, now):
        tk = tasks[ti]; pr = tk["pred"]
        seg = pr[si] if si < len(pr) else CHUNK * TOK_MS
        rem = max(seg, sum(pr[si:]) if si < len(pr) else seg)
        ready.append(dict(ti=ti, si=si, crit=tk["crit"], cls=tk["cls"], dl=tk["dl"], rdy=now,
                          est=seg, act=tk["act"][si], pred=seg, rem_pred=rem))

    def contention(nb_other):
        return 1.0 + (gamma - 1.0) * (nb_other / (m - 1)) if m > 1 else 1.0

    def misses(prop_i, now, dev):
        """RSM: non-preemptive EDF test; returns number of ready HI segments predicted to miss
        their deadline (inflated budgets, profiled contention) if segment prop_i is dispatched on dev."""
        nb = sum(1 for d in range(m) if busy[d] > now and d != dev) + 1
        g = contention(nb - 1)
        p = ready[prop_i]
        free = [max(busy[d], now) for d in range(m)]
        free[dev] = now + p["est"] * (1 + MARGIN) * g
        his = sorted((s for j, s in enumerate(ready) if j != prop_i and s["crit"] == HI), key=lambda s: s["dl"])
        cnt = 0
        for s in his:
            d = min(range(m), key=lambda x: free[x]); st = free[d]
            if st + s["rem_pred"] * (1 + MARGIN) * g > s["dl"]: cnt += 1
            free[d] = st + s["est"] * (1 + MARGIN) * g
        return cnt

    def choose(now, dev):
        nonlocal consec, safe_left, last
        stat["dec"] += 1
        R = ready
        cand = list(range(len(R)))
        if use_asa:
            hi_mode = now < mode_hi_until
            if hi_mode and any(s["crit"] == HI for s in R):
                cand = [i for i in cand if R[i]["crit"] == HI]
        sub = [R[i] for i in cand]
        def pick(fn): return cand[fn(sub, now)]
        if sched == "edf": return pick(e_edf)
        if sched == "crit": return pick(e_crit)
        if sched == "dq":
            s = dq_state(R, now, sum(1 for d in range(m) if busy[d] > now), m)
            a = dq.act(s, eps)
            if train and last is not None:
                dq.update(last[0], last[1], last[2], s)
            last = [s, a, 0.0]
            return pick(EXPERTS[a])
        # ---- ASA+ family
        if safe_left > 0:
            safe_left -= 1; return pick(e_edf)                     # offline-validated snapshot (EDF)
        if use_fast:
            fp = [i for i in cand if R[i]["cls"] == 0]
            if fp:
                stat["fast"] += 1; return min(fp, key=lambda i: R[i]["dl"])
        k = max(range(4), key=lambda j: rng.betavariate(alpha[j], beta[j])) if use_ts else rng.randrange(4)
        prop = pick(EXPERTS[k]); stat["arm"][k] += 1
        arm_used = k
        if use_rsm:
            hic = [i for i in cand if R[i]["crit"] == HI]
            rec = min(hic, key=lambda i: R[i]["dl"]) if hic else prop      # RECONSTRUCT: promote most urgent HI segment
            if rec != prop and misses(prop, now, dev) > misses(rec, now, dev):
                stat["rej"] += 1; consec += 1
                if use_ts: beta[k] += 1.0
                prop = rec; arm_used = None
                if consec >= 3: stat["cb"] += 1; safe_left = 50; consec = 0
            else: consec = 0
        seg_arm.setdefault(R[prop]["ti"], []).append(arm_used)
        return prop

    def dispatch(now):
        while True:
            free = [d for d in range(m) if running[d] is None]
            if not ready or not free: return
            dev = free[0]
            if sched.startswith("asa") and now < mode_hi_until and not any(s["crit"] == HI for s in ready):
                pass  # HI mode with no HI ready: LO may run (hold only suspends LO while HI waits)
            i = choose(now, dev)
            s = ready.pop(i)
            nb_other = sum(1 for d in range(m) if running[d] is not None)
            dur = s["act"] * contention(nb_other)
            running[dev] = s; busy[dev] = now + dur
            if started_first[s["ti"]] is None: started_first[s["ti"]] = now
            heapq.heappush(ev, (now + dur, dev))

    while True:
        next_arr = tasks[ai]["arr"] if ai < n else math.inf
        next_ev = ev[0][0] if ev else math.inf
        if next_arr == math.inf and next_ev == math.inf: break
        if next_arr <= next_ev:
            t = next_arr
            while ai < n and tasks[ai]["arr"] <= t: release(ai, 0, t); ai += 1
        else:
            t, dev = heapq.heappop(ev)
            s = running[dev]; running[dev] = None
            ti, si = s["ti"], s["si"]; tk = tasks[ti]
            # AMC: HI segment exceeding its LO budget -> HI mode
            if use_asa and tk["crit"] == HI and tk["act"][si] > tk["est"][si] * (1 + MARGIN):
                mode_hi_until = max(mode_hi_until, t + HOLD_MS); stat["hi_mode"] += 1
            if si + 1 < len(tk["est"]): release(ti, si + 1, t)
            else:
                done[ti] = t
                met = t <= tk["dl"]
                if not met:
                    if tk["crit"] == HI: miss_hi_new += 1
                    else: miss_lo_new += 1
                if use_ts and use_asa:
                    for a in seg_arm.get(ti, []):
                        if a is None: continue
                        alpha[a] = 0.999 * alpha[a] + (1.0 if met else 0.0)
                        beta[a] = 0.999 * beta[a] + (0.0 if met else 1.0)
                seg_arm.pop(ti, None)
        if sched == "dq" and train and last is not None:
            last[2] = -10.0 * miss_hi_new - 0.1 * miss_lo_new; miss_hi_new = miss_lo_new = 0
        dispatch(t)
    # ---- metrics
    comp = np.array(done); arr = np.array([x["arr"] for x in tasks]); dl = np.array([x["dl"] for x in tasks])
    crit = np.array([x["crit"] for x in tasks]); cls = np.array([x["cls"] for x in tasks])
    lat = comp - arr; met = comp <= dl
    hi = crit == HI
    out = dict(
        hi_met=100.0 * met[hi].mean(), lo_met=100.0 * met[~hi].mean(), all_met=100.0 * met.mean(),
        hi_p50=np.percentile(lat[hi], 50), hi_p95=np.percentile(lat[hi], 95), hi_p99=np.percentile(lat[hi], 99),
        inter_met=100.0 * met[cls == 0].mean(), llm_met=100.0 * met[cls == 1].mean(),
        thr=1000.0 * len(tasks) / comp.max(),
        rej_rate=stat["rej"] / max(1, stat["dec"]), cb=stat["cb"], himode=stat["hi_mode"],
    )
    return out, stat

def train_dq(m, gamma, rho, episodes=60, n=600, base=1000):
    dq = DoubleQ(seed=base + m)
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        tasks = gen_tasks(base + ep, n, m, rho)
        simulate(tasks, m, gamma, "dq", seed=base + ep, dq=dq, eps=eps, train=True)
    return dq
