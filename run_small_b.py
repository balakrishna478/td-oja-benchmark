"""Usage: python3 run_small_b.py [b ...]   (default: 0.25 0.4 0.656)

Small-b sweep at q=1 (contraction-limited branch, 2 b Delta* <= 1), a=60, 30 seeds, T=2e6."""
import numpy as np, os, time, sys
from multiprocessing import Pool
import tdoja_bench as B
from run_experiments import CKPTS

def job(args):
    seed, a, b = args
    return B.run_seed(seed, a=a, b=b, Tmax=2_000_000, ckpts=CKPTS)

if __name__ == '__main__':
    B.run_seed(0, Tmax=10, ckpts=[10])
    a = 60.0
    for b in [float(x) for x in sys.argv[1:]] or [0.25, 0.4, 0.656]:
        t = time.time()
        with Pool(4) as p:
            outs = p.map(job, [(s, a, b) for s in range(30)])
        keys = ['ef', 'V', 'crit', 'crit_g', 'min_eta', 'min_eta_t', 'tau_in', 'exits', 'last_exit', 'thetas']
        rec = {k: np.stack([o[i] for o in outs]) for i, k in enumerate(keys)}
        os.makedirs('results', exist_ok=True)
        np.savez_compressed(f'results/a60_b{b:.3f}_30seeds.npz', ckpts=CKPTS, seeds=np.arange(30), a=a, b=b, qs=B.QS, **rec)
        print(b, 'done', round(time.time() - t, 1), 's', flush=True)
