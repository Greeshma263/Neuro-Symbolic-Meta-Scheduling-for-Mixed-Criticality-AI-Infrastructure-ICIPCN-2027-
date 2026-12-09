ASA+ simulation study - reproduction
Requires Python 3, numpy, scipy, matplotlib. Single core: about 100 s per device count.
  python3 run_part.py 2          # m=2, gamma in {1.0,1.2,1.5,2.0}, rho=0.65 (30 seeds, 7 schedulers)
  python3 run_part.py 4
  python3 run_part.py 8
  python3 run_part.py 4 0.55 1.5 # load-sensitivity checks
  python3 run_part.py 4 0.75 1.5
  python3 analyze.py             # bootstrap CIs, Wilcoxon + Holm, Cliff's delta -> summary.json
  python3 make_outputs.py        # figure fig5.pdf and LaTeX table rows
Test seeds 0-29; Double-Q trains on seeds 1000+. All schedulers see identical arrivals (common random numbers).
