"""Run the extended experiments and save raw records to results/*.npz."""
import numpy as np, sys, os, time
from multiprocessing import Pool
import tdoja_bench as B

MAIN = [10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000]
GRID = np.unique(np.round(np.logspace(3, np.log10(2e6), 49)).astype(int))
CKPTS = np.unique(np.concatenate([MAIN, [m // 2 for m in MAIN], [m // 4 for m in MAIN], GRID]))

def job(args):
    seed, a, Tmax = args
    return B.run_seed(seed, a=a, Tmax=Tmax, ckpts=CKPTS[CKPTS <= Tmax])

def go(name, seeds, a, Tmax=2_000_000):
    t = time.time()
    with Pool(4) as p:
        outs = p.map(job, [(s, a, Tmax) for s in seeds])
    keys = ['ef', 'V', 'crit', 'crit_g', 'min_eta', 'min_eta_t', 'tau_in', 'exits', 'last_exit', 'thetas']
    rec = {k: np.stack([o[i] for o in outs]) for i, k in enumerate(keys)}
    os.makedirs('results', exist_ok=True)
    np.savez_compressed(f'results/{name}.npz', ckpts=CKPTS[CKPTS <= Tmax], seeds=np.array(seeds), a=a, qs=B.QS, **rec)
    print(name, 'done', round(time.time() - t, 1), 's', flush=True)

if __name__ == '__main__':
    B.run_seed(0, Tmax=10, ckpts=[10])  # compile
    go('replicate_a20_5seeds', list(range(5)), 20.0, Tmax=200_000)
    for a in [20.0, 40.0, 60.0, 100.0]:
        go(f'a{int(a)}_30seeds', list(range(30)), a)
    go('a20_200seeds', list(range(200)), 20.0)
