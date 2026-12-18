"""Summaries, tests and figures from results/*.npz -> results/summary.txt and figures/*.png"""
import numpy as np, os, json
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import tdoja_bench as B

QL = ['0.55', '2/3', '0.85', '1']
out = []
def P(*a): out.append(' '.join(str(x) for x in a))
def load(n): return dict(np.load(f'results/{n}.npz'))
def idx(ck, T): return int(np.where(ck == T)[0][0])
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj
def fit(ck, y, lo, hi):
    m = (ck >= lo) & (ck <= hi)
    return np.polyfit(np.log(ck[m]), np.log(y[..., m].T), 1)[0]
def ci(x):
    n = len(x); h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return x.mean() - h, x.mean() + h
PAPER = np.array([10_000, 20_000, 50_000, 100_000, 200_000])
summary = {}

def paired_block(d, T, label):
    ck = d['ckpts']; i = idx(ck, T); ef = d['ef']; nq = 4
    diffs = [ef[:, k, i] - ef[:, nq + k, i] for k in range(nq)]
    pt = [stats.ttest_rel(ef[:, k, i], ef[:, nq + k, i]).pvalue for k in range(nq)]
    pw = [stats.wilcoxon(dd).pvalue for dd in diffs]
    ph = holm(pt)
    P(f'\n[{label}] T={T:,}  n={ef.shape[0]} seeds')
    P(f'{"q":>5} {"coupled eF":>22} {"oracle eF":>22} {"paired diff (95% CI)":>34} {"d":>5} {"p":>9} {"p_Holm":>9} {"p_Wilcoxon":>10} {"#pos":>5}')
    rows = []
    for k in range(nq):
        c, o, dd = ef[:, k, i], ef[:, nq + k, i], diffs[k]; lo, hi = ci(dd)
        P(f'{QL[k]:>5} {c.mean():10.3e} ± {c.std(ddof=1):9.2e} {o.mean():10.3e} ± {o.std(ddof=1):9.2e}  {dd.mean():9.2e} [{lo:9.2e}, {hi:9.2e}] {dd.mean()/dd.std(ddof=1):5.2f} {pt[k]:9.2e} {ph[k]:9.2e} {pw[k]:10.2e} {int((dd>0).sum()):>3}/{len(dd)}')
        rows.append(dict(q=QL[k], coupled=c.mean(), coupled_sd=c.std(ddof=1), oracle=o.mean(), oracle_sd=o.std(ddof=1), diff=dd.mean(), lo=lo, hi=hi, d=dd.mean()/dd.std(ddof=1), p=pt[k], p_holm=ph[k], p_wil=pw[k], npos=int((dd > 0).sum()), n=len(dd)))
    return rows

def slope_block(d, lo, hi, label):
    ck = d['ckpts']; ef = d['ef']; nq = 4
    P(f'\n[{label}] log-log slopes over T in [{lo:,}, {hi:,}]')
    cm = fit(ck, d['crit'].mean(0), lo, hi); cs = fit(ck, d['crit'], lo, hi)
    P(f'  critic MSE: mean-curve {cm:.3f}; seedwise {cs.mean():.3f} ± {cs.std(ddof=1):.3f}, 95% CI [{ci(cs)[0]:.3f}, {ci(cs)[1]:.3f}]')
    rows = dict(critic=(cm, cs.mean(), *ci(cs)))
    for k in range(nq):
        mc = fit(ck, ef[:, k].mean(0), lo, hi); sw = fit(ck, ef[:, k], lo, hi); mo = fit(ck, ef[:, nq + k].mean(0), lo, hi)
        l, h = ci(sw)
        P(f'  q={QL[k]:>4}: coupled mean-curve {mc:6.3f}; seedwise {sw.mean():6.3f} ± {sw.std(ddof=1):.3f} CI [{l:6.3f}, {h:6.3f}]; oracle mean-curve {mo:6.3f}')
        rows[QL[k]] = (mc, sw.mean(), l, h, mo)
    return rows

def entry_block(d, label, eta_loc=0.5):
    ck = d['ckpts']; V = d['V']; nq = 4; v_in = B.GAP * (1 - eta_loc) / 4
    P(f'\n[{label}] basin diagnostics (eta_loc={eta_loc}, v_in={v_in:.4f}); p_in(T) upper estimate = fraction with V(W_T/2) > v_in')
    res = {}
    for k in range(2 * nq):
        nm = ('coupled ' if k < nq else 'oracle  ') + QL[k % nq]
        pin = {T: float((V[:, k, idx(ck, T // 2)] > v_in).mean()) for T in [20_000, 200_000, 2_000_000] if T // 2 in ck}
        tau = d['tau_in'][:, k]; ent = tau >= 0
        P(f'  {nm:>12}: entered {ent.sum()}/{len(tau)}; entry time median {np.median(tau[ent]) if ent.any() else np.nan:.0f}, max {tau[ent].max() if ent.any() else -1}; '
          f'runs with exit after entry {(d["exits"][:, k] > 0).sum()}; global min eta {d["min_eta"][:, k].min():.2e}; p_in est {pin}')
        res[nm] = dict(entered=int(ent.sum()), n=len(tau), tau_med=float(np.median(tau[ent])) if ent.any() else None, tau_max=int(tau[ent].max()) if ent.any() else None,
                       exits=int((d['exits'][:, k] > 0).sum()), min_eta=float(d['min_eta'][:, k].min()), pin=pin)
    return res

# 1. replication
d = load('replicate_a20_5seeds'); ck = d['ckpts']
P('=== 1. Replication of manuscript setting (a=20, seeds 0-4, T<=2e5) ===')
P('critic MSE at paper horizons:', [round(float(d['crit'][:, idx(ck, T)].mean()), 4) for T in PAPER], '(paper: 0.2707 at 1e4, 0.04846 at 2e5)')
summary['replicate'] = dict(paired=paired_block(d, 200_000, 'replication'), slopes=slope_block(d, 10_000, 200_000, 'replication'))
P('note: the paper fits on the 5 paper horizons only; we fit on all log-grid checkpoints in range.')
summary['replicate']['entry'] = entry_block(d, 'replication')

# 2. a=20, 30 seeds
d = load('a20_30seeds')
P('\n=== 2. a=20, 30 seeds, T<=2e6 ===')
s2 = dict(paired_2e5=paired_block(d, 200_000, 'a=20'), paired_2e6=paired_block(d, 2_000_000, 'a=20'),
          slopes_paper=slope_block(d, 10_000, 200_000, 'a=20'), slopes_last=slope_block(d, 200_000, 2_000_000, 'a=20'),
          entry=entry_block(d, 'a=20'))
summary['a20'] = s2

# 3. gain sweep
P('\n=== 3. Gain sweep, 30 seeds, T<=2e6 (threshold a > 49.81 for r_theta > 1) ===')
sweep = {}
for a in [20, 40, 60, 100]:
    d = load(f'a{a}_30seeds'); rth = 2 * 0.0100390344 * a
    P(f'\n--- a={a}, r_theta={rth:.3f}; critic-limited bound exponent {-min(rth,1):.3f} ---')
    sweep[a] = dict(rth=rth, slopes=slope_block(d, 200_000, 2_000_000, f'a={a}'), paired=paired_block(d, 2_000_000, f'a={a}'),
                    crit_2e6=float(d['crit'][:, idx(d['ckpts'], 2_000_000)].mean()), maxcrit=float(d['crit'].max()))
    P(f'  mean critic MSE at 2e6 {sweep[a]["crit_2e6"]:.3e}; max critic MSE at any checkpoint {sweep[a]["maxcrit"]:.3e}')
summary['sweep'] = sweep

# 4. 200 seeds
d = load('a20_200seeds')
P('\n=== 4. Robustness: a=20, 200 seeds ===')
summary['a20_200'] = dict(paired_2e5=paired_block(d, 200_000, 'a=20 n=200'), paired_2e6=paired_block(d, 2_000_000, 'a=20 n=200'),
                          slopes_last=slope_block(d, 200_000, 2_000_000, 'a=20 n=200'), entry=entry_block(d, 'a=20 n=200'))

os.makedirs('figures', exist_ok=True)
open('results/summary.txt', 'w').write('\n'.join(out))
json.dump(summary, open('results/summary.json', 'w'), indent=1, default=float)

# figures
d = load('a20_30seeds'); ck = d['ckpts']; m = ck >= 1000
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
for k in range(4):
    a_ = ax[k]
    for s in range(d['ef'].shape[0]):
        a_.loglog(ck[m], d['ef'][s, k, m], color='#3060c0', alpha=.08, lw=.7)
    a_.loglog(ck[m], d['ef'][:, k, m].mean(0), color='#3060c0', lw=2, label='coupled (mean)')
    a_.loglog(ck[m], d['ef'][:, 4 + k, m].mean(0), color='#d07020', lw=2, label='oracle (mean)')
    T0 = 200_000; i0 = idx(ck, T0); r = ck[m] / T0; y0 = d['ef'][:, k, i0].mean()
    a_.loglog(ck[m][ck[m] >= 2e4], y0 * (ck[m][ck[m] >= 2e4] / T0) ** -0.4016, 'k--', lw=1, label=r'$T^{-0.402}$')
    a_.set_title(f'q = {QL[k]}'); a_.set_xlabel('Horizon T')
ax[0].set_ylabel(r'$e_F(W_T)$'); ax[0].legend(fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig('figures/fig_a20_coupled_oracle.png', dpi=160)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
cols = {20: '#3060c0', 40: '#40a060', 60: '#d07020', 100: '#a03070'}
for a in [20, 40, 60, 100]:
    d = load(f'a{a}_30seeds'); ck = d['ckpts']; m = ck >= 1000
    ax[0].loglog(ck[m], d['crit'][:, m].mean(0), color=cols[a], lw=2, label=f'a={a}')
    ax[1].loglog(ck[m], d['ef'][:, 1, m].mean(0), color=cols[a], lw=2, label=f'coupled, a={a}')
ax[1].loglog(ck[m], d['ef'][:, 5, m].mean(0), 'k:', lw=2, label='oracle')
ax[0].set_title('Mean squared critic error'); ax[1].set_title(r'Mean $e_F(W_T)$, q = 2/3')
for a_ in ax: a_.set_xlabel('Horizon T'); a_.legend(fontsize=7)
fig.tight_layout(); fig.savefig('figures/fig_gain_sweep.png', dpi=160)
print('\n'.join(out))

# critic / target diagnostics (a=20, 30 seeds)
d = load('a20_30seeds'); ck = d['ckpts']; m = ck >= 1000
th = d['thetas']; ns = th.shape[0]
crit_norm = np.sqrt(d['crit'])
cov_err = np.empty((ns, len(ck))); drift = np.empty((ns, len(ck)))
for s_ in range(ns):
    for i in range(len(ck)):
        Ct = B.cov_of_theta(th[s_, i]); cov_err[s_, i] = np.linalg.norm(Ct - B.CSTAR, 2)
        w, V_ = np.linalg.eigh(Ct); UT = V_[:, ::-1][:, :2]
        drift[s_, i] = np.linalg.norm((np.eye(4) - UT @ UT.T) @ B.USTAR, 2)
with open('results/summary.txt', 'a') as f:
    f.write('\n\n=== 5. Critic/target diagnostics, a=20, 30 seeds ===\n')
    for T in [10_000, 200_000, 2_000_000]:
        i = idx(ck, T)
        f.write(f'T={T:,}: critic MSE {d["crit"][:, i].mean():.4f}; ||theta-theta*|| {crit_norm[:, i].mean():.4f}; ||C(theta)-C*||_2 {cov_err[:, i].mean():.4f}; ||sin Theta(U_T,U*)||_2 {drift[:, i].mean():.4f}\n')
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.loglog(ck[m], crit_norm[:, m].mean(0), lw=2, color='#3060c0', label=r'$\|\theta_T-\theta^\star\|$')
ax.loglog(ck[m], cov_err[:, m].mean(0), lw=2, color='#d07020', label=r'$\|C(\theta_T)-C^\star\|_2$')
ax.loglog(ck[m], drift[:, m].mean(0), lw=2, color='#40a060', label=r'$\|\sin\Theta(U_T,U^\star)\|_2$')
ax.set_xlabel('Horizon T'); ax.set_ylabel('Mean diagnostic error'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('figures/fig_a20_diagnostics.png', dpi=160)
