"""Percentile-bootstrap 95% intervals for MEAN-CURVE log-log slopes (the estimand the bounds control).
Resamples whole seeds (so checkpoint dependence within a seed is kept), refits OLS of log(mean over
resampled seeds) on log T over all recorded horizons in the window. 4000 resamples, rng seed 0."""
import numpy as np
NB = 4000
def slope(ck, Y, lo, hi):
    m = (ck >= lo) & (ck <= hi)
    return np.polyfit(np.log(ck[m]), np.log(Y[:, m].mean(0)), 1)[0]
def boot(ck, Y, lo, hi, nb=NB, seed=0):
    rng = np.random.default_rng(seed); m = (ck >= lo) & (ck <= hi); lx = np.log(ck[m]); Ym = Y[:, m]
    n = Y.shape[0]; idx = rng.integers(0, n, (nb, n))
    means = Ym[idx].mean(1)                      # nb x n_ck
    sl = np.polyfit(lx, np.log(means).T, 1)[0]
    return slope(ck, Y, lo, hi), np.percentile(sl, [2.5, 97.5])
def show(label, ck, Y, lo, hi):
    s, (a, b) = boot(ck, Y, lo, hi)
    print(f'{label:55s} [{lo:.0e},{hi:.0e}] n={Y.shape[0]:3d}: {s:.3f} [{a:.3f},{b:.3f}]')
L = lambda f: np.load(f'results/{f}.npz')
QL = ['0.55', '2/3', '0.85', '1']
if __name__ == '__main__':
    d = L('a20_30seeds'); ck = d['ckpts']
    print('== Table I (a=20, 30 seeds)')
    for k in range(4):
        for lo, hi in ((1e4, 2e5), (2e5, 2e6)):
            show(f'coupled q={QL[k]}', ck, d['ef'][:, k], lo, hi); show(f'oracle  q={QL[k]}', ck, d['ef'][:, 4 + k], lo, hi)
    print('== Critic (VIII-B)')
    show('critic MSE a=20', ck, d['crit'], 1e4, 2e5); show('critic MSE a=20', ck, d['crit'], 2e5, 2e6)
    d2 = L('a20_100seeds_T2e7'); c2 = d2['ckpts']
    show('critic MSE a=20 (100 seeds)', c2, d2['crit'], 2e6, 2e7)
    print('== VIII-C')
    d3 = L('a20_200seeds'); show('coupled q=1 a=20 (200 seeds)', d3['ckpts'], d3['ef'][:, 3], 2e5, 2e6)
    for lo, hi in ((2e5, 2e6), (2e6, 2e7), (6e6, 2e7)):
        show('coupled q=1 a=20 (100 seeds)', c2, d2['ef'][:, 3], lo, hi)
    show('coupled q=0.85 a=20 (100 seeds)', c2, d2['ef'][:, 2], 2e6, 2e7)
    print('== VIII-E/F (a=60 long, a=100)')
    d4 = L('a60_b3.000_100seeds_T2e7'); c4 = d4['ckpts']
    show('coupled q=1 a=60 (100 seeds)', c4, d4['ef'][:, 3], 2e6, 2e7); show('oracle q=1 a=60 (100 seeds)', c4, d4['ef'][:, 7], 2e6, 2e7)
    show('critic a=60 (100 seeds)', c4, d4['crit'], 2e6, 2e7)
    for a in (40, 60, 100):
        d5 = L(f'a{a}_30seeds'); show(f'coupled q=1 a={a}', d5['ckpts'], d5['ef'][:, 3], 2e5, 2e6)
    print('== VIII-G (entered by 2e5, common set)')
    for b in (0.656, 0.4, 0.25):
        d6 = L(f'a60_b{b:.3f}_30seeds'); c6 = d6['ckpts']; t = d6['tau_in']
        sel = (t[:, 3] >= 0) & (t[:, 3] <= 2e5) & (t[:, 7] >= 0) & (t[:, 7] <= 2e5)
        show(f'coupled b={b}', c6, d6['ef'][sel, 3], 2e5, 2e6); show(f'oracle  b={b}', c6, d6['ef'][sel, 7], 2e5, 2e6)
    d7 = L('a60_b0.250_100seeds_T2e7'); c7 = d7['ckpts']; t = d7['tau_in']; mm = c7[np.argmin(abs(c7 - 2e5))]
    sel = (t[:, 3] >= 0) & (t[:, 3] <= mm) & (t[:, 7] >= 0) & (t[:, 7] <= mm)
    show('coupled b=0.25 (100 seeds, 2e7)', c7, d7['ef'][sel, 3], 2e6, 2e7); show('oracle  b=0.25 (100 seeds, 2e7)', c7, d7['ef'][sel, 7], 2e6, 2e7)
