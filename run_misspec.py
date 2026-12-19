"""Misspecified-feature ablation: the critic uses only (1, x, x_i^2); the six cross terms are masked out.
Same process, seeds, gains, and protocol as run_experiments.py; the target is the eigenspace of C(theta*_sub)
for the projected TD fixed point theta*_sub (misspec_constants.py). Usage: python3 run_misspec.py [a ...]   (default: 20 60; about 12 s each)
Note: builds a masked copy of tdoja_bench.run from its source text (inspect), so keep the two in sync."""
import numpy as np, sys, time, inspect, os
from multiprocessing import Pool
from numba import njit
import tdoja_bench as B
from tdoja_bench import feats, grad, oja_step, eta_ef, vdef
from run_experiments import CKPTS
from misspec_constants import constants

src = inspect.getsource(B.run.py_func).replace('@njit(cache=True)\n', '')
src = src.replace('def run(', 'def run_masked(mask, ', 1)
src = src.replace('feats(x, phi)', 'feats(x, phi)\n    for j in range(15):\n        phi[j] *= mask[j]', 1)
src = src.replace('feats(xn, phin)', 'feats(xn, phin)\n        for j in range(15):\n            phin[j] *= mask[j]', 1)
ns = dict(np=np, feats=feats, grad=grad, oja_step=oja_step, eta_ef=eta_ef, vdef=vdef)
exec(src, ns)
run_masked = njit(ns['run_masked'])
MASK = np.r_[np.ones(9), np.zeros(6)]
K = constants()

def job(args):
    seed, a = args
    W0 = np.linalg.qr(np.random.default_rng(seed + 3000).standard_normal((4, 2)))[0]
    v_in = K['gap'] * 0.5 / 4
    return run_masked(MASK, seed, np.ascontiguousarray(W0), a, 500.0, 3.0, B.QS, 2_000_000, CKPTS, B.F, np.diag(B.Qm).copy(),
                      B.ZETA, B.GAMMA, B.CR, B.CE, 100.0, K['theta'], K['U'], K['C'], K['lam'][:2].sum(), v_in, 0.5)

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    for a in [float(x) for x in sys.argv[1:]] or [20.0, 60.0]:
        t = time.time()
        with Pool(4) as p:
            outs = p.map(job, [(s, a) for s in range(30)])
        keys = ['ef', 'V', 'crit', 'crit_g', 'min_eta', 'min_eta_t', 'tau_in', 'exits', 'last_exit', 'thetas']
        rec = {k: np.stack([o[i] for o in outs]) for i, k in enumerate(keys)}
        np.savez_compressed(f'results/misspec_a{int(a)}_30seeds.npz', ckpts=CKPTS, seeds=np.arange(30), a=a, qs=B.QS,
                            theta_star=K['theta'], muA=K['muA'], **rec)
        print(a, 'done', round(time.time() - t, 1), 's', flush=True)
