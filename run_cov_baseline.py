"""Usage: python3 run_cov_baseline.py [a ...]   (default: 20 60)

Streaming-covariance baseline (Sec IV's C_hat_T) on the same trajectories as the main runs.

Replays the exact environment and critic stream of tdoja_bench.run (same RNG calls), and keeps
  S_t   = sum_{j<t} g_j g_j^T                      (uniform average and, via checkpoints, tail average)
  Cw_t  : Cw <- (1-c/(j+t0)) Cw + c/(j+t0) g g^T   (harmonic forgetting, c=3, weights ~ j^(c-1))
for the coupled gradient g_j = grad(theta_j, X_j) and for the oracle gradient grad(theta*, X_j).
Writes results/covbaseline_a{a}_30seeds.npz with the checkpoint matrices.
"""
import numpy as np, os, sys, time
from multiprocessing import Pool
from numba import njit
import tdoja_bench as B
from tdoja_bench import feats, grad
from run_experiments import CKPTS

@njit(cache=True)
def replay(seed, a, t0, cw, Tmax, ckpts, Fm, Qd, zeta, gamma, cr, ce, radius, th_star):
    np.random.seed(seed)
    nc = ckpts.shape[0]
    th = np.zeros(15); x = np.empty(4); xn = np.empty(4)
    for i in range(4):
        x[i] = (2 * np.random.random() - 1) * cr
    phi = np.empty(15); phin = np.empty(15); g = np.empty(4); gs = np.empty(4)
    S = np.zeros((2, 4, 4)); Cw = np.zeros((2, 4, 4))
    S_out = np.empty((nc, 2, 4, 4)); Cw_out = np.empty((nc, 2, 4, 4)); th_out = np.empty((nc, 15))
    ci = 0
    feats(x, phi)
    for t in range(Tmax + 1):
        while ci < nc and ckpts[ci] == t:
            S_out[ci] = S; Cw_out[ci] = Cw; th_out[ci] = th; ci += 1
        if t == Tmax:
            break
        rew = 0.0
        for i in range(4):
            rew -= Qd[i] * x[i] * x[i]
        if np.random.random() < zeta:
            for i in range(4):
                xn[i] = (2 * np.random.random() - 1) * cr
        else:
            for i in range(4):
                s = 0.0
                for j in range(4):
                    s += Fm[i, j] * x[j]
                xn[i] = s + (2 * np.random.random() - 1) * ce
        feats(xn, phin)
        grad(th, x, g); grad(th_star, x, gs)
        gam = min(1.0, cw / (t + t0))
        for i in range(4):
            for j in range(4):
                S[0, i, j] += g[i] * g[j]; S[1, i, j] += gs[i] * gs[j]
                Cw[0, i, j] += gam * (g[i] * g[j] - Cw[0, i, j]); Cw[1, i, j] += gam * (gs[i] * gs[j] - Cw[1, i, j])
        v = 0.0; vn = 0.0
        for j in range(15):
            v += th[j] * phi[j]; vn += th[j] * phin[j]
        delta = rew + gamma * vn - v
        al = a / (t + t0)
        nrm = 0.0
        for j in range(15):
            th[j] += al * delta * phi[j]; nrm += th[j] ** 2
        nrm = np.sqrt(nrm)
        if nrm > radius:
            for j in range(15):
                th[j] *= radius / nrm
        for i in range(4):
            x[i] = xn[i]
        for j in range(15):
            phi[j] = phin[j]
    return S_out, Cw_out, th_out

def job(args):
    seed, a = args
    return replay(seed, a, 500.0, 3.0, 2_000_000, CKPTS, B.F, np.diag(B.Qm).copy(), B.ZETA, B.GAMMA, B.CR, B.CE, 100.0, B.THETA_STAR)

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    for a in [float(x) for x in sys.argv[1:]] or [20.0, 60.0]:
        t = time.time()
        with Pool(4) as p:
            outs = p.map(job, [(s, a) for s in range(30)])
        S = np.stack([o[0] for o in outs]); Cw = np.stack([o[1] for o in outs]); th = np.stack([o[2] for o in outs])
        np.savez_compressed(f'results/covbaseline_a{int(a)}_30seeds.npz', ckpts=CKPTS, S=S, Cw=Cw, thetas=th, a=a)
        print(a, 'done', round(time.time() - t, 1), 's', flush=True)
