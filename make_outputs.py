import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = json.load(open("summary.json"))
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":6.5,"axes.linewidth":0.5,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False})
G=[1.0,1.2,1.5,2.0]
sty={"edf":("Static EDF","#8c8c88","o","-"),"crit":("Static Crit-EDF","#2b6cb0","s","--"),"dq":("Double-Q","#7f77dd","^",":"),"asa":("ASA+","#1d9e75","D","-")}
fig,axs=plt.subplots(1,4,figsize=(7.1,1.85))
def series(m,s,met):
    mu=[];lo=[];hi=[]
    for g in G:
        d=S[f"{m}|{g}|0.65"][s][met]; mu.append(d[0]); lo.append(d[0]-d[1]); hi.append(d[2]-d[0])
    return mu,lo,hi
for ax,m in zip(axs[:3],[2,4,8]):
    for s,(nm,c,mk,ls) in sty.items():
        mu,lo,hi=series(m,s,"hi_met")
        ax.errorbar(G,mu,yerr=[lo,hi],color=c,marker=mk,ms=3,lw=1.4 if s=="asa" else 0.9,ls=ls,capsize=1.5,elinewidth=0.5,label=nm)
    ax.set_title(f"({'abc'[[2,4,8].index(m)]}) HI deadline met, $m$={m}",fontsize=6.5);ax.set_xlabel("contention factor $\\gamma$");ax.set_ylim(0,102);ax.set_xticks(G)
axs[0].set_ylabel("HI deadlines met (%)")
ax=axs[3]
for s in ["edf","crit","asa"]:
    nm,c,mk,ls=sty[s]; mu,lo,hi=series(4,s,"lo_met")
    ax.errorbar(G,mu,yerr=[lo,hi],color=c,marker=mk,ms=3,lw=1.4 if s=="asa" else 0.9,ls=ls,capsize=1.5,elinewidth=0.5,label=nm)
ax.set_title("(d) LO deadline met, $m$=4",fontsize=6.5);ax.set_xlabel("contention factor $\\gamma$");ax.set_ylim(0,102);ax.set_xticks(G);ax.set_ylabel("LO deadlines met (%)")
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=4,frameon=False,fontsize=6,bbox_to_anchor=(0.5,-0.02))
fig.tight_layout(pad=0.4,rect=(0,0.08,1,1));fig.savefig("fig5.pdf");plt.close()

# ---- LaTeX results table
def cell(d): return f"{d[0]:.1f}$\\pm${(d[2]-d[1])/2:.1f}"
rows=[]
for m in [2,4,8]:
    for g in G:
        k=f"{m}|{g}|0.65"; d=S[k]; t=d["tests"]
        def mark(b):
            x=t[f"{b}|hi_met"]
            if x["padj"]<0.05: return "$^{\\uparrow}$" if x["diff"]>0 else "$^{\\downarrow}$"
            return ""
        c=[cell(d[s]["hi_met"])+mark(s) for s in ["edf","crit","dq"]]+[f"\\textbf{{{cell(d['asa']['hi_met'])}}}"]+[cell(d[s]["hi_met"])+mark(s) for s in ["asa_norsm","asa_nots","asa_nofast"]]
        lo=[f"{d['crit']['lo_met'][0]:.1f}",f"{d['asa']['lo_met'][0]:.1f}"]
        rows.append(f"{m} & {g:.1f} & "+" & ".join(c+lo)+" \\\\")
    if m!=8: rows.append("\\addlinespace[1pt]")
open("tab_results.tex","w").write("\n".join(rows))
# ---- key numbers for the text
for k,d in S.items():
    t=d["tests"]
    print(k,"asa-crit hi",round(t["crit|hi_met"]["diff"],2),"p",round(t["crit|hi_met"]["padj"],4),"d",round(t["crit|hi_met"]["cliff"],2),
          "| p99 asa/crit/edf", round(d["asa"]["hi_p99"][0]),round(d["crit"]["hi_p99"][0]),round(d["edf"]["hi_p99"][0]),
          "| p99 test crit", round(t["crit|hi_p99"]["diff"],1), round(t["crit|hi_p99"]["padj"],4),
          "| rej",round(d["asa"]["rej_rate"]*100,2),"% cb",round(d["asa"]["cb"],1),"thr asa/crit",round(d["asa"]["thr"][0],1),round(d["crit"]["thr"][0],1))
