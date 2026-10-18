# P3 verification (read only)

Run by `python scripts/verify_p3.py`. PASS and FAIL are rules. INFO is a fact to read.

**Result: 1 CHECK(S) FAIL**

## Checks over all runs

- V5 PASS: dev: VAL flights = splits file for all 8 runs, same for both models, 4 parts disjoint and = DEV (9156 flights), no HOLDOUT
- V5 PASS: random: VAL flights = splits file for all 8 runs, same for both models, 4 parts disjoint and = DEV (9156 flights), no HOLDOUT
- V8 PASS: docs/results/B1.md equals a new render from the run files

## Per run

### A0_dev0_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 PASS: 24 epochs, best 19, stop early_stop, AUROC 0.8205
- V4 PASS: AUROC recomputed 0.8205 = metrics.json; n 2289, 1166 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit 429634f61 dirty=false: training code equals the code now

### A0_dev1_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 PASS: 26 epochs, best 21, stop early_stop, AUROC 0.8146
- V4 PASS: AUROC recomputed 0.8146 = metrics.json; n 2289, 1127 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### A0_dev2_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 PASS: 29 epochs, best 24, stop early_stop, AUROC 0.8103
- V4 PASS: AUROC recomputed 0.8103 = metrics.json; n 2289, 1097 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### A0_dev3_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 PASS: 26 epochs, best 21, stop early_stop, AUROC 0.8026
- V4 PASS: AUROC recomputed 0.8026 = metrics.json; n 2289, 1089 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### A0_random0_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 FAIL: max_epochs but epochs_run 30, 5 epochs after the best
- V4 PASS: AUROC recomputed 0.8083 = metrics.json; n 2289, 1119 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### A0_random1_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 PASS: 30 epochs, best 28, stop max_epochs, AUROC 0.8220
- V4 PASS: AUROC recomputed 0.8220 = metrics.json; n 2289, 1120 before-flights
- V6 INFO: resumed after epoch 20
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### A0_random2_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 PASS: 29 epochs, best 24, stop early_stop, AUROC 0.8313
- V4 PASS: AUROC recomputed 0.8313 = metrics.json; n 2289, 1120 before-flights
- V6 INFO: resumed after epoch 10
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### A0_random3_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 16, lr 0.001, no limits)
- V3 PASS: 30 epochs, best 27, stop max_epochs, AUROC 0.8263
- V4 PASS: AUROC recomputed 0.8263 = metrics.json; n 2289, 1120 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_dev0_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 14 epochs, best 9, stop early_stop, AUROC 0.7657
- V4 PASS: AUROC recomputed 0.7657 = metrics.json; n 2289, 1166 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_dev1_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 30 epochs, best 27, stop max_epochs, AUROC 0.8203
- V4 PASS: AUROC recomputed 0.8203 = metrics.json; n 2289, 1127 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_dev2_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 30 epochs, best 30, stop max_epochs, AUROC 0.8287
- V4 PASS: AUROC recomputed 0.8287 = metrics.json; n 2289, 1097 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_dev3_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 23 epochs, best 18, stop early_stop, AUROC 0.8121
- V4 PASS: AUROC recomputed 0.8121 = metrics.json; n 2289, 1089 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_random0_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 30 epochs, best 30, stop max_epochs, AUROC 0.8105
- V4 PASS: AUROC recomputed 0.8105 = metrics.json; n 2289, 1119 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_random1_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 29 epochs, best 24, stop early_stop, AUROC 0.8113
- V4 PASS: AUROC recomputed 0.8113 = metrics.json; n 2289, 1120 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_random2_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 30 epochs, best 27, stop max_epochs, AUROC 0.8171
- V4 PASS: AUROC recomputed 0.8171 = metrics.json; n 2289, 1120 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

### InceptionTime_random3_s0
- V1 PASS: all 7 files present
- V2 PASS: config as expected (batch size 8, lr 0.001, no limits)
- V3 PASS: 30 epochs, best 26, stop max_epochs, AUROC 0.8409
- V4 PASS: AUROC recomputed 0.8409 = metrics.json; n 2289, 1120 before-flights
- V6 INFO: no resume (ran straight through)
- V7 PASS: run commit d452e55ac dirty=true: training code equals the code now

## Summary

- Runs that were stopped and resumed: 2 (A0_random1_s0, A0_random2_s0)
- A resumed run restarts at its last finished epoch. The epoch order depends only on seed and epoch, so the recipe is the same. GPU arithmetic is not bit exact, so the last decimals can differ from a run without a stop.
