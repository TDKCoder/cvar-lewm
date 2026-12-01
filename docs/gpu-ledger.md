# GPU ledger

`scripts/submit_job.sh` appends a row when a job is submitted. Fill in `actual_h` and `actual_SU`
from the reservation app (reserve.dsmlp.ucsd.edu, Dashboard -> SU Budget) after the job ends.

Weekly budget (default, confirm on the Dashboard): 10 SU per member per workspace, Mon 00:00 to Mon 00:00 Pacific.

| submitted (PT) | job | class | peak? | est_h | est_SU | pod | actual_h | actual_SU | notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-13 18:46 | smoke-eval-pusht | medium | peak | 1.0 | 1.000 | cvl-smoke-eval-pusht |  |  | Phase 0 GPU smoke: get_cost/encode/collect timings, 10-ep upstream eval, closed-loop kick check (250 ep) |
| 2026-11-29 04:50 | evict-test-eval-pusht | medium | off-peak | 1.0 | 0.500 | cvl-evict-test-eval-pusht |  |  | Eviction test: kick check on our pairs 50-99 (250 ep, replication); Rohan deletes the pod mid-run, then resubmits |
| 2026-11-29 04:57 | evict-test-eval-pusht | medium | off-peak | 1.0 | 0.500 | cvl-evict-test-eval-pusht |  |  | Eviction test: kick check on our pairs 50-99 (250 ep, replication); Rohan deletes the pod mid-run, then resubmits |
| 2026-11-29 12:42 | collect-main-grid | medium | off-peak | 1.5 | 0.750 | cvl-collect-main-grid |  |  | Collect + encode the 3 main-grid conditions (p 0/0.05/0.15, medium kicks): 4 collector processes -> GPU encoder NEVER RAN: stuck in Init ~30 min (node's course-workspace NFS mount failed, 'No route to host'); deleted by hand ~13:10, resubmitted 13:14 |
| 2026-11-29 13:14 | collect-main-grid | medium | off-peak | 1.5 | 0.750 | cvl-collect-main-grid |  |  | Collect + encode the 3 main-grid conditions (p 0/0.05/0.15, medium kicks): 4 collector processes -> GPU encoder |
| 2026-11-29 14:17 | ref-pretrained-pusht | medium | off-peak | 1.0 | 0.500 | cvl-ref-pretrained-pusht |  |  | Pretrained-LeWM reference row of the main grid: our pairs 100-199 x p 0/0.05/0.15 (medium) x eval seeds 0,1 (600 ep). LEFT NO RUN DIR (no log 30 min after launch, likely stuck in Init like the 12:42 collect); requeued 2026-11-30 |
| 2026-11-30 13:14 | train-heads-p015-s0 | medium | off-peak | 4.5 | 2.250 | cvl-train-heads-p015-s0 |  |  | Train det, mix, flow heads at p = 0.15, seed 0 (3 runs, 100 epochs each); logs per-step time = the training-time measurement. STUCK IN INIT (course-workspace FailedMount on node n54 where checked); deleted, no training done |
| 2026-11-30 13:24 | train-heads-p015-s0 | medium | off-peak | 4.5 | 2.250 | cvl-train-heads-p015-s0 |  |  | Train det, mix, flow heads at p = 0.15, seed 0 (3 runs, 100 epochs each); logs per-step time = the training-time measurement. STUCK IN INIT (course-workspace FailedMount on node n54 where checked); deleted, no training done |
| 2026-11-30 14:07 | train-heads-p015-s0 | medium | off-peak | 4.5 | 2.250 | cvl-train-heads-p015-s0 |  |  | Train det, mix, flow heads at p = 0.15, seed 0 (3 runs, 100 epochs each); logs per-step time = the training-time measurement. STUCK IN INIT (course-workspace FailedMount on node n54 where checked); deleted, no training done |
| 2026-11-30 14:13 | train-heads-p015-s0 | medium | off-peak | 4.5 | 2.250 | cvl-train-heads-p015-s0 |  |  | Train det, mix, flow heads at p = 0.15, seed 0 (3 runs, 100 epochs each); logs per-step time = the training-time measurement. STOPPED by Rohan ~14:20 after ~3 det epochs: 17.1 ms/step (A5000), det val flat from epoch 1 -> recipe changed (decision 2026-11-30), requeued |
| 2026-11-30 15:28 | train-heads-p015-s0 | medium | off-peak | 1.5 | 0.750 | cvl-train-heads-p015-s0 |  |  | Train det, mix, flow heads at p = 0.15, seed 0 (<= 20 epochs each, early stop patience 3, best-val weights); fresh run dir train-p0.15-s0-es. Finished: det chosen 2/5, mix 6/9, flow 20/20 (cap) in runs/train-p0.15-s0-es; training wall 0.57 h |
| 2026-11-30 18:14 | ref-pretrained-pusht | medium | peak | 1.0 | 1.000 | cvl-ref-pretrained-pusht |  |  | Pretrained-LeWM reference row of the main grid: our pairs 100-199 x p 0/0.05/0.15 (medium) x eval seeds 0,1 (600 ep) |
