"""100 seeds at a=20 to T=2e7 (61 log-spaced checkpoints). Stores subspace errors, Rayleigh deficits,
critic errors and critic parameters in results/a20_100seeds_T2e7.npz. About 4 minutes on 4 cores."""
import numpy as np, os, time
from multiprocessing import Pool
import tdoja_bench as B

CK = np.unique(np.round(np.logspace(3, np.log10(2e7), 61)).astype(int))

def job(s):
    o = B.run_seed(s, a=20.0, Tmax=int(2e7), ckpts=CK)
    return o[0], o[2], o[3], o[9], o[1]

if __name__ == '__main__':
    B.run_seed(0, Tmax=10, ckpts=[10])  # compile
    t = time.time()
    with Pool(4) as p:
        outs = p.map(job, range(100))
    os.makedirs('results', exist_ok=True)
    np.savez_compressed('results/a20_100seeds_T2e7.npz', ckpts=CK, seeds=np.arange(100),
                        ef=np.stack([o[0] for o in outs]), crit=np.stack([o[1] for o in outs]),
                        crit_g=np.stack([o[2] for o in outs]), thetas=np.stack([o[3] for o in outs]),
                        V=np.stack([o[4] for o in outs]))
    print('done', round(time.time() - t, 1), 's')
