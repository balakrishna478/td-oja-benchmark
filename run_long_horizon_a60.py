"""100 seeds to T=2e7 at a=60: baseline b=3 (Cor 4 entry check) and small gain b=0.25 (Sec VIII-G).
Usage: python3 run_long_horizon_a60.py [b ...]   (default: 3.0 0.25; about 5 min per b on 4 cores)"""
import numpy as np, os, time, sys
from multiprocessing import Pool
import tdoja_bench as B
CK = np.unique(np.round(np.logspace(3, np.log10(2e7), 61)).astype(int))
def job(args):
    s, b = args
    o = B.run_seed(s, a=60.0, b=b, Tmax=int(2e7), ckpts=CK)
    return o
if __name__ == '__main__':
    B.run_seed(0, Tmax=10, ckpts=[10])
    os.makedirs('results', exist_ok=True)
    for b in [float(v) for v in sys.argv[1:]] or [3.0, 0.25]:
        t = time.time()
        with Pool(4) as p:
            outs = p.map(job, [(s, b) for s in range(100)])
        keys = ['ef', 'V', 'crit', 'crit_g', 'min_eta', 'min_eta_t', 'tau_in', 'exits', 'last_exit', 'thetas']
        rec = {k: np.stack([o[i] for o in outs]) for i, k in enumerate(keys)}
        np.savez_compressed(f'results/a60_b{b:.3f}_100seeds_T2e7.npz', ckpts=CK, seeds=np.arange(100), a=60.0, b=b, qs=B.QS, **rec)
        print(b, 'done', round(time.time() - t, 1), 's', flush=True)
