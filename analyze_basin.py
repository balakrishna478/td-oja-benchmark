"""Basin and long-horizon numbers quoted in Sec. VIII that analyze.py does not print.

1. Last exit below eta_loc after entry (200-seed run).
2. Sandwich check Delta* e_F(W) <= V(W) <= R_lambda e_F(W) at every stored checkpoint.
3. 100-seed a=20 run to T=2e7: critic and subspace slopes over [2e5,2e6], [2e6,2e7], [6e6,2e7].
4. Entry condition of Corollary 4 (sharper harmonic): fraction of coupled q=1 runs with
   V(W_m) > v_in^(c) = v_eps/4 at the checkpoint m nearest T^delta, where
   v_eps = (Delta*^2/R_lambda)(1 - sqrt(1 - eps/Delta*)) and delta = 1 - min(1,r_theta)/(3 c_max) - 0.02,
   c_max = 2(Delta* - eps). Prints the eps used in the paper and a grid of eps for the gain sweep.
"""
import glob
import numpy as np
from scipy import stats
import tdoja_bench as B

D = B.GAP; RL = B.LAM[0] - B.LAM[-1]; MU_A = 0.0100390344
print(f'Delta* = {D:.4f}, R_lambda = {RL:.4f}, Delta*^2/R_lambda = {D * D / RL:.4f}')

# 1. last exit
d = np.load('results/a20_200seeds.npz')
print('\n[1] a=20, 200 seeds: latest exit below eta_loc after entry, by run type '
      '(coupled q=.55,2/3,.85,1 | oracle ...; -1 = none):', d['last_exit'].max(0), '-> max', d['last_exit'].max())

# 2. sandwich
viol = tot = 0
for f in sorted(glob.glob('results/*.npz')):
    z = np.load(f)
    if 'V' in z.files and 'ef' in z.files:
        V, ef = z['V'], z['ef']
        viol += int(((D * ef > V + 1e-12) | (V > RL * ef + 1e-12)).sum()); tot += V.size
print(f'\n[2] sandwich Delta* e_F <= V <= R_lambda e_F: {viol} violations in {tot} stored (seed, run, checkpoint) values')

# 3. long horizon
z = np.load('results/a20_100seeds_T2e7.npz'); ck = z['ckpts']
def slope(y, lo, hi):
    m = (ck >= lo) & (ck <= hi); return np.polyfit(np.log(ck[m]), np.log(y[..., m].T), 1)[0]
def ci(x): return stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x))
print(f'\n[3] a=20, 100 seeds, T<=2e7; mean critic MSE at T=2e7: {z["crit"][:, -1].mean():.2e}')
for lo, hi in [(2e5, 2e6), (2e6, 2e7), (6e6, 2e7)]:
    s = slope(z['crit'], lo, hi); l, h = ci(s)
    print(f'  [{lo:.0e},{hi:.0e}] critic MSE: mean-curve {slope(z["crit"].mean(0), lo, hi):.3f}, seedwise {s.mean():.3f} [{l:.3f},{h:.3f}]')
    for r, nm in [(2, 'coupled q=0.85'), (3, 'coupled q=1'), (6, 'oracle q=0.85'), (7, 'oracle q=1')]:
        s = slope(z['ef'][:, r], lo, hi); l, h = ci(s)
        print(f'      {nm:15s}: mean-curve {slope(z["ef"][:, r].mean(0), lo, hi):.3f}, seedwise {s.mean():.3f} [{l:.3f},{h:.3f}]')

# 4. entry condition into N_c
def nonentry(z, T, delta, eps_rel, r=3):
    ck = z['ckpts']; i = int(np.argmin(np.abs(ck - T ** delta)))
    v_eps = D * D / RL * (1 - np.sqrt(1 - eps_rel))
    return (z['V'][:, r, i] > v_eps / 4).mean(), ck[i], v_eps / 4
def delta_for(eps_rel, a):
    return 1 - min(1, 2 * MU_A * a) / (3 * 2 * D * (1 - eps_rel)) - 0.02
print('\n[4] Corollary 4 entry condition, coupled q=1: fraction with V(W_m) > v_in^(c), m = checkpoint nearest T^delta')
dl = delta_for(0.4, 20)
for name, f, T in [('200 seeds', 'results/a20_200seeds.npz', 2e5), ('200 seeds', 'results/a20_200seeds.npz', 2e6),
                   ('100 seeds', 'results/a20_100seeds_T2e7.npz', 2e7)]:
    p, m, vin = nonentry(np.load(f), T, dl, 0.4)
    print(f'  a=20, eps=0.4 Delta*, delta={dl:.3f}, v_in^(c)={vin:.4f}, {name}: T={T:.0e}, m={m}: {p:.3f}')
for a, eps_paper in [(40, 0.25), (60, 0.2), (100, 0.2)]:
    z = np.load(f'results/a{a}_30seeds.npz')
    print(f'  a={a} (paper uses eps={eps_paper} Delta*); eps/Delta*, delta, fraction at T=2e5 -> 2e6:')
    for e in np.round(np.arange(0.05, 0.55, 0.05), 2):
        dl = delta_for(e, a); p1 = nonentry(z, 2e5, dl, e)[0]; p2 = nonentry(z, 2e6, dl, e)[0]
        print(f'     {e:.2f}  {dl:.3f}  {p1:.2f} -> {p2:.2f}' + ('   <- paper' if np.isclose(e, eps_paper) else ''))
