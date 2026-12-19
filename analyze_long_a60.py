"""a=60, b=3, 100 seeds to 2e7: Corollary 4 entry check and q=1 slopes over the extra decade."""
import numpy as np, tdoja_bench as B
from scipy import stats
d = np.load('results/a60_b3.000_100seeds_T2e7.npz'); ck = d['ckpts']; V = d['V'][:, 3, :]; ef = d['ef']
D = B.GAP; R = B.LAM[0] - B.LAM[-1]
for eps, dl in ((0.2, 0.707), (0.15, 0.72)):
    c_max = 2 * (1 - eps) * D; dmax = 1 - 1 / (3 * c_max)
    vin = D ** 2 / R * (1 - np.sqrt(1 - eps)) / 4
    out = []
    for T in (2e5, 2e6, 2e7):
        i = np.argmin(abs(np.log(ck) - dl * np.log(T)))
        out.append(f'T={T:.0e}: m={ck[i]}, nonentry={np.mean(V[:, i] > vin):.2f} ({int(np.sum(V[:, i] > vin))}/100)')
    print(f'eps={eps}D*, delta={dl} (admissible < {dmax:.3f}), v_in^c={vin:.4f}:', '; '.join(out))
for lo, hi in ((2e5, 2e6), (2e6, 2e7)):
    m = (ck >= lo) & (ck <= hi); lx = np.log(ck[m])
    for name, r in (('coupled q=1', 3), ('oracle q=1', 7), ('coupled q=0.85', 2)):
        ms = np.polyfit(lx, np.log(ef[:, r, m].mean(0)), 1)[0]
        ps = np.array([np.polyfit(lx, np.log(e[m]), 1)[0] for e in ef[:, r, :]])
        ci = stats.t.interval(.95, len(ps) - 1, ps.mean(), stats.sem(ps))
        print(f'[{lo:.0e},{hi:.0e}] {name}: mean-curve {ms:.3f}, seedwise {ps.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}]')
mc = (ck >= 2e6) & (ck <= 2e7)
print('critic MSE slope [2e6,2e7]:', round(np.polyfit(np.log(ck[mc]), np.log(d['crit'][:, mc].mean(0)), 1)[0], 3))
i = np.searchsorted(ck, 2e7) if ck[-1] >= 2e7 else -1
print('E e_F at 2e7 coupled/oracle q=1:', ef[:, 3, -1].mean(), ef[:, 7, -1].mean(), 'last exit max:', d['last_exit'].max())
