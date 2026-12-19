"""Sec VIII-G: of the seeds conditioned on entry into {V<=v_in} (eta_loc=0.5) by m=2e5, how many are
also inside N_c={V<=v_eps} (and below v_eps/4) at m? Also Pr(tau<=m) for the proportionality factor."""
import numpy as np, tdoja_bench as B
D = B.GAP; R = B.LAM[0] - B.LAM[-1]
for b in (0.656, 0.4, 0.25):
    d = np.load(f'results/a60_b{b:.3f}_30seeds.npz'); ck = d['ckpts']; t = d['tau_in']; i = np.searchsorted(ck, 200000)
    sel = (t[:, 3] >= 0) & (t[:, 3] <= 2e5) & (t[:, 7] >= 0) & (t[:, 7] <= 2e5)
    out = [f'b={b}: n={sel.sum()}/30, Pr(tau<=m) coupled={np.mean((t[:,3]>=0)&(t[:,3]<=2e5)):.2f}']
    for eps in (0.2, 0.1):
        ve = D ** 2 / R * (1 - np.sqrt(1 - eps))
        for name, r in (('coupled', 3), ('oracle', 7)):
            V = d['V'][sel, r, i]
            out.append(f'eps={eps}: {name} in N_c {int((V <= ve).sum())}/{sel.sum()}, below v_eps/4 {int((V <= ve / 4).sum())}/{sel.sum()}')
    print('\n  '.join(out))
d = np.load('results/a60_b0.250_100seeds_T2e7.npz'); ck = d['ckpts']; t = d['tau_in']; mm = ck[np.argmin(abs(ck - 2e5))]
sel = (t[:, 3] >= 0) & (t[:, 3] <= mm) & (t[:, 7] >= 0) & (t[:, 7] <= mm)
ve = D ** 2 / R * (1 - np.sqrt(1 - 0.2))
for T in (2e5, 2e6, 2e7):
    i = np.argmin(abs(ck - T))
    print(f'b=0.25 100 seeds, entered by {mm} (n={sel.sum()}): in N_c(eps=0.2) at {ck[i]}: coupled {int((d["V"][sel,3,i]<=ve).sum())}, oracle {int((d["V"][sel,7,i]<=ve).sum())}')
