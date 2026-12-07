"""The parameters PREREG.md locks, in one place for the driver and the scoring code. Changing anything here after
PREREG.md is committed is an amendment and must be recorded there first."""

ETA = 0.05             # plain SGD LR (half the largest grid LR stable for every arm on every development seed)
HORIZON = 5000         # SGD updates after the fork (t = 250)
STREAM = 1             # minibatch stream: seed 9,100,000 + 1000 seed + 1, identical for the four arms
N_PRED = 8192          # prediction-bank draws (seed 70,004)
RTOL = 1e-5            # LSODA rtol (atol = 1e-3 rtol), float64
W = 10                 # observed crossing: centered moving average over 2W + 1 logs (logs every t = 1 = 20 updates)
DELTA_MIN = 50         # smallest timing difference worth claiming (updates): 2 x pooled stream SD of ordinary T
SD_PAIR = 25.7         # development pooled stream SD of the paired delay T_1/2 - T_2 (updates), w = 10
ROT_TOL = 20          # a seed whose rotation control crosses more than this many updates from the ordinary arm is void
SHARED_T = 1080.0      # shared-onset baseline: median development ordinary crossing (updates after the fork)
FIG_SEEDS = {32: (8, 9, 10, 11, 12, 13, 14, 15), 64: (0, 1, 2, 3, 4, 5, 6, 7)}  # first triggered seed is shown
HELDOUT = {32: tuple(range(8, 16)), 64: tuple(range(8))}


def params(r):
    return dict(eta=ETA, horizon=HORIZON, stream=STREAM, n_pred=N_PRED, rtol=RTOL, w=W, delta_min=DELTA_MIN,
                trunk_device='cuda', fc_device='cuda', arm_device='cuda', r=r)
