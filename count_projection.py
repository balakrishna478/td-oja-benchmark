"""How often does the projection onto the radius-100 ball act? Replays the critic of the main runs
(same RNG calls as tdoja_bench.run) and counts steps with ||theta + alpha*delta*phi|| > 100."""
import numpy as np
from multiprocessing import Pool
from numba import njit
import tdoja_bench as B
from tdoja_bench import feats

@njit(cache=True)
def count(seed, a, t0, Tmax, Fm, Qd, zeta, gamma, cr, ce, radius):
    np.random.seed(seed)
    th = np.zeros(15); x = np.empty(4); xn = np.empty(4); phi = np.empty(15); phin = np.empty(15)
    for i in range(4):
        x[i] = (2 * np.random.random() - 1) * cr
    feats(x, phi)
    n = 0; maxn = 0.0
    for t in range(Tmax):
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
        v = 0.0; vn = 0.0
        for j in range(15):
            v += th[j] * phi[j]; vn += th[j] * phin[j]
        delta = rew + gamma * vn - v
        al = a / (t + t0); nrm = 0.0
        for j in range(15):
            th[j] += al * delta * phi[j]; nrm += th[j] ** 2
        nrm = np.sqrt(nrm)
        if nrm > maxn:
            maxn = nrm
        if nrm > radius:
            n += 1
            for j in range(15):
                th[j] *= radius / nrm
        for i in range(4):
            x[i] = xn[i]
        for j in range(15):
            phi[j] = phin[j]
    return n, maxn

def job(args):
    s, a = args
    return count(s, a, 500.0, 2_000_000, B.F, np.diag(B.Qm).copy(), B.ZETA, B.GAMMA, B.CR, B.CE, 100.0)

if __name__ == '__main__':
    with Pool(4) as p:
        for a in (20.0, 40.0, 60.0, 100.0):
            r = np.array(p.map(job, [(s, a) for s in range(30)]))
            print(f'a={a:.0f}: projection steps total {int(r[:,0].sum())} over 30 seeds x 2e6 steps; max pre-projection norm {r[:,1].max():.2f}')
