"""Misspecified-feature ablation: slopes and paired tests vs predicted exponents."""
import numpy as np
from scipy import stats
from misspec_constants import constants
K = constants(); print('muA', K['muA'], 'minRe', K['minre'])
QL = ['0.55', '2/3', '0.85', '1']
for a in (20, 60):
    d = np.load(f'results/misspec_a{a}_30seeds.npz'); ck = d['ckpts']; ef = d['ef']
    rth = 2 * K['muA'] * a
    m = (ck >= 2e5) & (ck <= 2e6); lx = np.log(ck[m])
    cs = np.polyfit(lx, np.log(d['crit'][:, m].mean(0)), 1)[0]
    i6 = np.searchsorted(ck, 2_000_000)
    print(f'a={a}: r_theta={rth:.3f}, critic MSE slope {cs:.3f}, critic MSE at 2e6 {d["crit"][:, i6].mean():.2e}')
    ps = []
    for k in range(4):
        q = [0.55, 2/3, 0.85, 1][k]
        sc = np.polyfit(lx, np.log(ef[:, k, m].mean(0)), 1)[0]; so = np.polyfit(lx, np.log(ef[:, 4 + k, m].mean(0)), 1)[0]
        diff = ef[:, k, i6] - ef[:, 4 + k, i6]; p = stats.ttest_rel(ef[:, k, i6], ef[:, 4 + k, i6]).pvalue; ps.append(p)
        print(f'  q={QL[k]}: coupled {sc:.3f} (pred {-min(q, rth) if q < 1 else -min(1, rth):.3f}), oracle {so:.3f}, '
              f'coupled {ef[:, k, i6].mean():.2e} oracle {ef[:, 4+k, i6].mean():.2e}, diff {diff.mean():.2e}, p {p:.1e}')
    o = np.argsort(ps); adj = np.empty(4); run = 0
    for r, i in enumerate(o): run = max(run, (4 - r) * ps[i]); adj[i] = min(1, run)
    print('  Holm', np.array2string(adj, precision=2), ' entered by 2e6:', (d['tau_in'] >= 0).mean(), ' last exit', d['last_exit'].max())

# Squared cross block ||U2^T (C(theta_T) - C*_sub) U*_sub||_F^2 at T=2e6, a=20 (seed mean): where the critic error sits
import tdoja_bench as B
lam, ev = np.linalg.eigh(K['C']); U1, U2 = ev[:, ::-1][:, :2], ev[:, ::-1][:, 2:]
d = np.load('results/misspec_a20_30seeds.npz'); i6 = np.searchsorted(d['ckpts'], 2_000_000)
cb = np.mean([np.linalg.norm(U2.T @ (B.cov_of_theta(d['thetas'][s, i6]) - K['C']) @ U1) ** 2 for s in range(d['thetas'].shape[0])])
err = (d['thetas'][:, i6] - K['theta']) ** 2
print(f'a=20, T=2e6: squared cross block {cb:.2e}; mean squared critic error by coordinate (largest first):',
      ', '.join(f'theta[{j}] {err[:, j].mean():.1e}' for j in np.argsort(-err.mean(0))[:3]))
