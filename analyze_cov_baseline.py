"""Compare the streaming-covariance baseline C_hat_T (uniform, tail [T/2,T], harmonic-forgetting c=3)
with coupled Oja (q=0.85, q=1) on identical trajectories. Mean e_F and mean-curve slopes over [2e5,2e6]."""
import numpy as np, tdoja_bench as B
U = B.USTAR; k = 2
def ef_of(C):
    w, V = np.linalg.eigh(C); Uh = V[:, -k:]
    return k - np.linalg.norm(U.T @ Uh) ** 2
for a in (20, 60):
    b = np.load(f'results/covbaseline_a{a}_30seeds.npz'); d = np.load(f'results/a{a}_30seeds.npz'); ck = b['ckpts']
    Ts = [20000, 200000, 2000000]
    rows = {}
    for name, r in (('uniform', 0), ('uniform oracle', 1)):
        rows[name] = lambda T, r=r: np.mean([ef_of(b['S'][s, np.searchsorted(ck, T), r] / T) for s in range(30)])
    for name, r in (('tail [T/2,T]', 0), ('tail oracle', 1)):
        rows[name] = lambda T, r=r: np.mean([ef_of((b['S'][s, np.searchsorted(ck, T), r] - b['S'][s, np.searchsorted(ck, T // 2), r]) / (T - T // 2)) for s in range(30)])
    for name, r in (('forgetting c=3', 0), ('forgetting oracle', 1)):
        rows[name] = lambda T, r=r: np.mean([ef_of(b['Cw'][s, np.searchsorted(ck, T), r]) for s in range(30)])
    for name, r in (('Oja q=0.85', 2), ('Oja q=1', 3), ('Oja oracle q=1', 7)):
        rows[name] = lambda T, r=r: d['ef'][:, r, np.searchsorted(ck, T)].mean()
    m = (ck >= 200000) & (ck <= 2000000); lx = np.log(ck[m])
    print(f'a = {a}')
    for name, f in rows.items():
        vals = [f(T) for T in Ts]
        if 'tail' in name:
            sl = np.polyfit(np.log(Ts[1:]), np.log(vals[1:]), 1)[0]
        else:
            sl = np.polyfit(lx, np.log([f(int(T)) for T in ck[m]]), 1)[0]
        print(f'  {name:18s} ' + '  '.join(f'{v:.2e}' for v in vals) + f'   slope {sl:.3f}')
