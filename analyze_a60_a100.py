"""Why q=1 coupled error is lower at a=100 than a=60 despite higher late critic MSE."""
import numpy as np, tdoja_bench as B
U2 = B.EV[:, 2:]; US = B.USTAR
for a in (60, 100):
    d = np.load(f'results/a{a}_30seeds.npz'); ck = d['ckpts']; th = d['thetas']
    out = []
    for T in (1000, 3000, 10000, 100000, 200000, 2000000):
        i = np.searchsorted(ck, T)
        cross = np.mean([np.linalg.norm(U2.T @ (B.cov_of_theta(th[s, i]) - B.CSTAR) @ US) ** 2 for s in range(th.shape[0])])
        full = np.mean([np.linalg.norm(B.cov_of_theta(th[s, i]) - B.CSTAR) ** 2 for s in range(th.shape[0])])
        crit = d['crit'][:, i].mean(); critg = d['crit_g'][:, i].mean()
        ef = d['ef'][:, 3, i].mean(); efo = d['ef'][:, 7, i].mean()
        out.append(f'T={T:>8} crit={crit:.2e} critg={critg:.2e} |C-C*|^2={full:.2e} cross^2={cross:.2e} ef_c={ef:.2e} ef_or={efo:.2e}')
    print('a =', a); print('\n'.join(out))

# Gap-weighted cross block: near U*, the graph coordinates obey dT_ji = beta*(-delta_ji T_ji + E_ji) + noise,
# so a slowly varying critic error gives T_ji ~ E_ji/delta_ji and e_F excess ~ sum (E_ji/delta_ji)^2.
lam = B.LAM; delta = np.array([[lam[i] - lam[j] for i in range(2)] for j in range(2, 4)])
print('\ngap-weighted cross block  sum_(ji) (E_ji/delta_ji)^2, seed mean')
for a in (60, 100):
    d = np.load(f'results/a{a}_30seeds.npz'); ck = d['ckpts']; th = d['thetas']
    row = []
    for T in (10000, 100000, 200000, 2000000):
        i = np.searchsorted(ck, T)
        gw = np.mean([np.sum(((U2.T @ (B.cov_of_theta(th[s, i]) - B.CSTAR) @ US) / delta) ** 2) for s in range(th.shape[0])])
        exc = (d['ef'][:, 3, i] - d['ef'][:, 7, i]).mean()
        row.append(f'T={T}: gw={gw:.2e} excess={exc:.2e}')
    print('a =', a, ' | '.join(row))
    E = np.array([U2.T @ (B.cov_of_theta(th[s, np.searchsorted(ck, 2000000)]) - B.CSTAR) @ US for s in range(th.shape[0])])
    print('   mean E_ji^2 by entry at 2e6:\n', np.round((E ** 2).mean(0), 7))
