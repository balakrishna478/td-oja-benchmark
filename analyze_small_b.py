"""Slopes for the small-b q=1 sweep (a=60): mean-curve and per-seed log-log slopes over [2e5,2e6]."""
import numpy as np, tdoja_bench as B
from scipy import stats
for b in (0.25, 0.4, 0.656, 3.0):
    f = f'results/a60_b{b:.3f}_30seeds.npz' if b != 3.0 else 'results/a60_30seeds.npz'
    d = np.load(f); ck = d['ckpts']
    m = (ck >= 200000) & (ck <= 2000000)
    lx = np.log(ck[m])
    out = [f'b={b} 2bD*={2*b*B.GAP:.3f}']
    for name, r in (('coupled', 3), ('oracle', 7)):
        ef = d['ef'][:, r, :]
        mean_slope = np.polyfit(lx, np.log(ef[:, m].mean(0)), 1)[0]
        ps = np.array([np.polyfit(lx, np.log(ef[s, m]), 1)[0] for s in range(ef.shape[0])])
        ci = stats.t.interval(.95, len(ps) - 1, ps.mean(), stats.sem(ps))
        i5, i6 = np.searchsorted(ck, 200000), np.searchsorted(ck, 2000000)
        out.append(f'{name}: mean-curve {mean_slope:.3f}, per-seed {ps.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}], E e_F {ef[:, i5].mean():.2e} -> {ef[:, i6].mean():.2e}')
    ent = d['tau_in'][:, 3]
    out.append(f'entered eta_loc=0.5 basin by 2e6: {np.mean(ent >= 0):.2f}, median tau_in {np.median(ent[ent>=0]) if (ent>=0).any() else -1:.0f}; max e_F at 2e5 {d["ef"][:,3,np.searchsorted(ck,200000)].max():.3f}')
    print('\n  '.join(out))

print('\nconditional on entry (V<=v_in, eta_loc=0.5) by T=2e5, separately for each run type')
for b in (0.25, 0.4, 0.656):
    d = np.load(f'results/a60_b{b:.3f}_30seeds.npz'); ck = d['ckpts']
    m = (ck >= 200000) & (ck <= 2000000); lx = np.log(ck[m])
    s = [f'b={b}']
    for name, r in (('coupled', 3), ('oracle', 7)):
        sel = (d['tau_in'][:, r] >= 0) & (d['tau_in'][:, r] <= 200000)
        ef = d['ef'][sel, r, :]
        ms = np.polyfit(lx, np.log(ef[:, m].mean(0)), 1)[0]
        ps = np.array([np.polyfit(lx, np.log(e[m]), 1)[0] for e in ef])
        ci = stats.t.interval(.95, len(ps) - 1, ps.mean(), stats.sem(ps))
        s.append(f'{name}: n={sel.sum()}, mean-curve {ms:.3f}, per-seed {ps.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}]')
    sel = (d['tau_in'][:, 3] >= 0) & (d['tau_in'][:, 3] <= 200000) & (d['tau_in'][:, 7] >= 0) & (d['tau_in'][:, 7] <= 200000)
    i6 = np.searchsorted(ck, 2000000)
    s.append(f'paired (both entered, n={sel.sum()}): coupled/oracle E e_F at 2e6 = {d["ef"][sel,3,i6].mean()/d["ef"][sel,7,i6].mean():.2f}')
    print('\n  '.join(s))

print('\nsame seed set: both the coupled and the oracle run entered by T=2e5')
for b in (0.25, 0.4, 0.656):
    d = np.load(f'results/a60_b{b:.3f}_30seeds.npz'); ck = d['ckpts']
    m = (ck >= 200000) & (ck <= 2000000); lx = np.log(ck[m])
    sel = (d['tau_in'][:, 3] >= 0) & (d['tau_in'][:, 3] <= 200000) & (d['tau_in'][:, 7] >= 0) & (d['tau_in'][:, 7] <= 200000)
    r = [np.polyfit(lx, np.log(d['ef'][sel, k, :][:, m].mean(0)), 1)[0] for k in (3, 7)]
    print(f'b={b}: n={sel.sum()}, coupled {r[0]:.3f}, oracle {r[1]:.3f}')
