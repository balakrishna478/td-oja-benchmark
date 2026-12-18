"""Sec. VIII-C diagnostic: why the a=20 coupled subspace error decays more slowly than the critic MSE.
Needs results/a20_100seeds_T2e7.npz (from run_long_horizon.py) and A from verify_constants.py.
Prints mean-curve log-log slopes of the critic MSE, ||C(theta)-C*||_F^2, the cross block ||U2^T (C(theta)-C*) U*||_F^2,
the instantaneous target drift e_F(U_T), and the coupled e_F, plus the same quantities on the deterministic TD mean path."""
import numpy as np
from scipy.linalg import expm
import tdoja_bench as B
ns = {}; exec(open('verify_constants.py').read().split('# Holm')[0], ns); A = ns['A']
n = np.load('results/a20_100seeds_T2e7.npz'); ck = n['ckpts']; th = n['thetas']
w, V = np.linalg.eigh(B.CSTAR); U, U2 = V[:, ::-1][:, :2], V[:, ::-1][:, 2:]
def parts(theta):
    C = B.cov_of_theta(theta); D = C - B.CSTAR; _, v = np.linalg.eigh(C)
    return np.linalg.norm(D) ** 2, np.linalg.norm(U2.T @ D @ U) ** 2, 2 - np.linalg.norm(U.T @ v[:, -2:]) ** 2
def sl(x, y, lo, hi):
    i = (x >= lo) & (x <= hi); return round(np.polyfit(np.log(x[i]), np.log(y[i]), 1)[0], 3)
W = [(2e5, 2e6), (2e6, 2e7), (6e6, 2e7)]
P = np.array([[parts(th[s, i]) for i in range(len(ck))] for s in range(th.shape[0])])
print('slowest eigenvalues of A:', np.round(sorted(np.linalg.eigvals(A), key=lambda z: z.real)[:4], 5))
for name, y in [('critic MSE', n['crit']), ('critic MSE w/o const', n['crit_g']), ('||C-C*||^2', P[..., 0]),
                ('cross block', P[..., 1]), ('drift e_F(U_T)', P[..., 2]), ('coupled e_F q=0.85', n['ef'][:, 2]), ('coupled e_F q=1', n['ef'][:, 3])]:
    print(f'{name:22s}', [sl(ck, y.mean(0), *w) for w in W])
mp = np.array([B.THETA_STAR - expm(-20 * A * np.log((t + 500) / 500)) @ B.THETA_STAR for t in ck])
Q = np.array([parts(m) for m in mp]); cm = ((mp - B.THETA_STAR) ** 2).sum(1)
for name, y in [('mean path critic', cm), ('mean path cross', Q[:, 1]), ('mean path drift', Q[:, 2])]:
    print(f'{name:22s}', [sl(ck.astype(float), y, *w) for w in W])
