"""Initial rates on the 262,144-draw rate bank for the development fork checkpoints (coordinator, 1 thread, about
90 s per seed). Writes results/dev_rates_large_s<seed>.json.

    PYTHONPATH=. python -m studies.induction_clones.dev_rates 0 1 2 3 4 5 6 7"""
import json
import sys
import time

import torch

from studies.induction_clones import clones as K
from studies.induction_clones import driver as Dr
from studies.rhm import train as T

if __name__ == '__main__':
    torch.set_num_threads(1)
    forks = json.load(open(Dr.HERE / 'results' / 'dev_fork.json'))['seeds']
    for s in map(int, sys.argv[1:]):
        fork = forks[str(s)]['fork']
        m32, _, _, ck = Dr.Tr.load(Dr.dev_ckpt(s, fork), 'cpu')
        t = time.time()
        out = K.large_slopes(K.clone(m32, 1.0).double(), ck['cfg'], K.probe_bank(K.DISC_SEED))
        out.update(seconds=time.time() - t, seed=s, fork=fork)
        T.dump(Dr.HERE / 'results' / f'dev_rates_large_s{s}.json', out)
        print(s, out['rate_D'], flush=True)
