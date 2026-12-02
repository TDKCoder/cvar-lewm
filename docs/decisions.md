# Decisions and deviations

Newest on top. Format: `## YYYY-MM-DD: <choice>` then context, options considered, why, and
whether it changes anything promised in the proposal.

## 2026-12-01 (evening): ablation swaps CVaR alpha 0.1 for CVaR_0.25 at S = 32 (flow and mix); H3 p = 0 spread explained

- **Ablation change (Rohan, optional if smoke-tested by 23:30).** In `jobs/queue/ablate-p015.sh` the flow
  `cvar:0.1` cell (at S = 8, `ceil(0.8) = 1`: the max of 8 samples) is replaced by `cvar:0.25@s32` for flow
  **and** mix at p0.15. Question: does H2 fail because 8 samples are too few (Proposition 3) or because
  the predicted spread is too narrow (H3: spread ratio 0.40-0.69)? Read-out: compare CVaR@S32 − mean@S8
  with CVaR@S8 − mean@S8 (main-s0), per head, same 100 pairs.
  - Code: `cvar/eval/closed_loop.py` `parse_cell` takes an `@s<S>` suffix (any order with `@n<k>`);
    without one the run's `--S` applies, so every existing cell spec parses as before (unit test
    `tests/test_closed_loop.py::test_parse_cell_suffixes`). S is already in the log key. Analysis labels
    such cells `cvar0.25@S32` (`analysis/main_grid.py`), and `--ablate` adds the S = 32 comparisons.
  - Mix weights: `SKIP_TRAIN="mix-p0.15" REUSE_RUN=train-p0.15-s0-es`, the weights main-s0 evaluated.
  - **Kept (Rohan, 2026-12-01 evening),** although it adds ~1 SU in a week where ~4.5 SU are needed and
    at most ~5.3 may be left: for the talk, why H2 failed matters more than a second seed of a null
    result. main-s1-lite still runs after it, p0.15 first (`PS="0.15 0"`), as far as the budget allows.
  - Not compared: mean at S = 32. The mean of 8 vs 32 samples differs only by Monte-Carlo noise in the
    score, so CVaR@S32 is compared with the S = 8 mean. A mean@S32 cell would cost another ~1 h of GPU.
  - Cost: plan time ~linear in samples per candidate (su_plan's `a + b P`; main-s0 measured 6.65 s flow /
    6.10 s mix per plan call at S = 8) -> ~73 + ~65 min for the two S = 32 cells. The job goes from
    <= 80 min to ~3.3 h expected (~1.65 SU); est_hours 1.75 -> 4.0. Not measured on a GPU at
    N = 300 x 32 rollouts per CEM iteration.
  - Smoke test 2026-12-01 17:48-18:03 (worker, `tests/main_jobs_smoke.sh`, log `runs/_bg/smoke-main-s32b.log`):
    all steps exit as expected (main-s0 0, s1-lite 75 then 0, main-s1 0, ablate 0, `failed phases: none`);
    ablation 10 episodes = (4 flow + 1 mix) cells x 2 pairs with the right (S, n_euler, alpha); mix weights
    from the reuse dir; CRN and no duplicates; MAIN_JOBS_RECORDS PASS. CPU plan time per call: flow S = 32
    7.8 s vs S = 8 2.3 s (3.4x), mix S = 32 7.0 s, so 4x for the GPU estimate is on the safe side. The
    smoke test now finds main-s0.sh in jobs/submitted/ (it had moved; the first try exited 127 there).
- **H3 truth at p = 0 (Rohan's question).** The truth used the env config default, `randomize_physics:
  false`, as training and the grid do. Checked in the worker: applied flag 0, damping 0, block mass 1.0
  in every rollout (the drawn drag/mass values are only logged). The within-item cost std of 1.4 comes
  from the per-rollout reset seed: `PushT.reset` places a random goal pose in a rebuilt pymunk space
  before the state is set, and that leaves seed-dependent contact state. With one seed for all
  rollouts the spread is exactly 0. With per-rollout seeds, 11.3% of rollouts (224 of 1,984) leave
  their item's median outcome, 59 of 62 items have at least one, and 5 items carry 45% of the summed
  std. Eval and training episodes are reset with per-episode seeds too, so this is noise the heads saw.
  **Nothing regenerated.** The earlier "friction/mass" attribution in EXPERIMENTS and the one-pager is
  corrected. Diagnostic: `runs/h3-check/p0_diag.json` (worker).

## 2026-12-01 (afternoon): the laptop slept during the chain; delete finished pods immediately

- **What happened.** main-s0 (submitted 01:05 by `submit_at.sh`) ran cleanly and finished at 08:59:19.
  - 2,100 episodes, `done; failed phases: none`.
  - The chain's 5-min polls stopped after 07:40, because Rohan's laptop went to sleep.
  - At 13:33 the laptop woke, the script found the shared SSH connection gone, and it stopped, as designed.
  - ablate-p015 and main-s1-lite were never submitted.
  - The finished pod sat Completed from 08:59 to 16:10 (~7.2 h) until Rohan deleted it.
- **Cost.** Off-peak 08:59-16:00 (7.0 h x 0.5) plus peak 16:00-16:10 (0.17 h x 1) = ~3.7 SU, if
  finished pods bill (the "high" assumption of 2026-11-30; the dashboard is still down, so unknown).
- **SU left this week (estimate, ledger only):**
  - Spent since the last estimate: ref 21:35-21:44 (peak, ~0.15-0.2 SU) and main-s0 running 7.9 h
    off-peak (3.95 SU).
  - If neither stuck nor finished pods bill: 9.4 - 4.1 = **~5.3 SU** left.
  - If both bill: 6.3 - 4.1 - 3.7 < 0, i.e. **already out**. A submission then shows OnDemandLeaseDenied,
    and submit_at stops.
  - Tonight's chain needs ~3.5 SU (ablate <= 0.67 + lite ~2.8; job headers).
- **Rules (Rohan):**
  - **The laptop must not sleep while a chain runs** (until the last job has ended and been deleted).
    Plugged in, sleep "Never" on AC, lid close "Do nothing" (or lid open). The chain is a laptop
    process: if the laptop sleeps, polling stops and the SSH connection dies.
  - **Delete finished pods immediately.** A Completed/Error pod holds the namespace's only GPU and may
    bill until it is deleted. submit_at.sh deletes the pods it submitted as soon as it sees them end. If
    the chain stopped (or a job was submitted by hand), whoever sees "finished" first deletes the pod:
    `ssh dsmlp kubectl delete pod cvl-<job>`.
- **Measured job timings** (runs/main-s0/env.txt, A5000) replaced the su_plan estimates in the ablate and
  lite headers. Eval of the 7 cells takes 112 min at p0.15 and 81 min at p0. Flow/mix plan calls take
  6.6/6.1 s vs det 1.04 s.
  - ablate-p015's est_hours went 1.0 -> 1.75. Its 85-min runtime limit was below the measured ~80 min,
    and a limit stop would end the chain before lite.

## 2026-12-01: H3 reading conventions; main-grid analysis tools; proposed verdict rules

- **H3 coverage reference = 0.753, not 0.80** (S = 32, interval [q_0.1, q_0.9] by numpy linear
  interpolation; 0.622 at S = 8). It is the coverage of a perfectly calibrated model, by exchangeability,
  simulated (200k trials) and confirmed on the truth itself. The spec's "target 0.8" holds only as S grows.
  Report coverage next to this reference.
- **Energy score:** keep the spec's V-statistic (score.py) for the reported numbers, compare only at
  equal S (32), and give the unbiased U-statistic next to it where S differs (`results/h3/check/`).
- **Main-grid analysis:** `analysis/main_grid.py` (+ `notebooks/main_grid.ipynb`) makes the figures and
  the paired comparisons that `aggregate.py --diff` cannot form, because CVaR vs mean also differs in
  alpha, and flow vs det also differs in S and n_euler. It uses the same pair-bootstrap definitions and
  is cross-checked against aggregate.py (`analysis/check_main_grid.py`: cells exact, paired differences
  equal aggregate's on the reference row, plain-loop recomputation). Cell numbers in EXPERIMENTS still
  come from aggregate.py + verify_summary.py.
- **Proposed verdict rules (Claude, for Rohan's review),** written before the full grid
  (`docs/results-onepager.md`):
  - supported = the stated sign with a 95% CI excluding 0;
  - not supported = the CI excludes 0 with the opposite sign;
  - otherwise inconclusive;
  - "match at p = 0" = the CI of the difference lies within ±0.10 success.
- Code freeze while the Dec 1 chain runs (Rohan): no edits under cvar/, jobs/, scripts/, tests/. The H3
  check ran from a copy in the cluster store (`sync.sh put`, `remote.sh --no-sync`), not a tree sync.

## 2026-11-30 (late): submit_at.sh chains jobs; it deletes only pods it submitted; tonight's chain

- **Chain mode (Rohan's request).** `scripts/submit_at.sh HH:MM job1 job2 ... [models] [--last-start HH:MM] [--dry-run]`:
  - submits job1 at HH:MM Pacific; for each next job it polls every 5 min until the previous pod is
    Succeeded/Failed (kubectl: Completed/Error), deletes that pod, and submits the next one with the
    same rules (4-min check; Init/FailedMount -> delete, requeue, next model, at most 3 tries).
  - **Stops (and logs why) when:** the previous job's env.txt shows failed phases; a lease is denied
    (out of SU); it is past `--last-start` (default 12:00 Pacific) when the next job would start; the
    shared SSH connection is gone (or 3 pod queries in a row fail).
  - **Claude's additions, for review:** it also stops when the previous job did not finish (ABORT,
    "interrupted", no "done" line, or pod Failed): starting the next job would leave a gap, and a
    resubmission resumes the unfinished one. A pod that is already Failed at the 4-min check with an
    ABORT or failed phases is not retried on another GPU model (another GPU doesn't fix a quota or
    data problem). On a lease denial the Pending pod is deleted and the job requeued (before, it was
    left Pending), so nothing can start unattended later. The last job is waited for and deleted too.
  - Only lines of `runs/<RUN_ID>/env.txt` written after the submission are read (line count noted
    before submitting), so an older run's "done" line never counts. Each job's JOB-META line now
    carries `run=<RUN_ID>`; the script refuses a job without it.
- **Pod deletion rule (Rohan, after deleting cvl-worker by accident at 20:28).** The script deletes
  only `cvl-<job>` pods it submitted itself in that run, never `cvl-worker` and never a pod it finds:
  the old "delete Succeeded/Failed cvl-* pods before submitting" step is gone. If any cvl-* GPU pod it
  did not submit exists when a job is due, the chain stops and says so. Rohan deletes strays himself.
- **Tests:** `tests/submit_at_sim.sh` (local, no cluster: fake kubectl/ssh/submit_job) covers a clean
  3-job chain, failed phases, Init retry on the next model, lease denial, a stray pod (kept), SSH loss,
  the time cutoff, a crash with only an old "done" line, an interrupt, an abort before the 4-min
  check, the dry run, and a missing run=. 30/30 pass. Claude did not run the script against the
  cluster.
- **Tonight (Rohan):** `01:05 ref-pretrained-pusht -> main-s0 -> ablate-p015 -> main-s1-lite`. The
  ablation goes before seed 1 (cheap; seed 1 is what the budget may not cover); lite, not full, given
  6.3-9.4 SU left. Expected ends (header estimates, raw GPU-h): ref ~01:20, main-s0 ~07:10, ablate
  ~07:55, lite ~12:00. Pessimistic: main-s0 ~10:15, ablate ~11:15, lite starts ~11:20 (< 12:00) and
  runs to ~18:00, i.e. ~2 h at the peak rate (from 16:00).
- **Worker.** cvl-worker was deleted at 20:28 (by accident) while the H3 score loop ran; Claude
  restarted it at 20:30 and relaunched the loop (`runs/_bg/h3-score2.log`, 20-min rescans for 11.5 h,
  until ~08:05; finished score files are skipped).

## 2026-11-30 (night): Replan to Thu Dec 3; chained off-peak jobs; H3 design

- **Rohan's decisions.**
  - Rohan presents results in class on **Thu Dec 3** (night). The last GPU results are due Wed Dec 2
    evening; Thursday is slides.
  - The budget is the binding constraint (10 SU per week, Mon-Mon; no new SU before the deadline). GPU
    work runs off-peak (1 AM-4 PM) in a few long chained jobs.
  - **Priorities:** (1) seed-0 main grid; (2) H3 calibration on the CPU worker; (3) seed-1 main grid;
    (4) a small flow ablation.
  - **Cut:** TwoRoom, the drag/mass conditions, the S and beta sweeps.
  - **Back in the plan, cut on Nov 29:** seed 1; alpha in {0.1, 0.5} (only in the ablation);
    flow n_euler = 1 (in the ablation, with mean and CVaR: Proposition 2 says it should behave like det).
  - **Jobs** (`jobs/queue/`, body `jobs/lib/main_pipeline.sh`):
    - `main-s0` (Rohan starts it Tue 01:05): train flow p0.15 at the 40-epoch cap, then det/mix/flow at
      p0 and p0.05. Then the seed-0 grid on pairs 100-199: det once, mix and flow x {mean, mean+std
      beta = 1, CVaR alpha = 0.25}, S = 8, n_euler = 4, CRN as in the kick check.
    - `main-s1`: the same for seed 1 (all 9 heads).
    - `main-s1-lite`: seed 1 at p in {0, 0.15} only, the fallback if the budget looks short Tue morning.
    - `ablate-p015`: flow p0.15 seed 0: n_euler = 1 with mean and CVaR_0.25, plus CVaR alpha in {0.1, 0.5}.
    - All run in order of importance: p0.15, then p0, then p0.05; flow before mix. Every phase and cell
      resumes; a failure must not lose finished cells; est_hours <= 11.
  - `scripts/submit_at.sh` (below) submits them unattended.
- **Claude's choices in the jobs (open to change):**
  1. **Per p:** one training phase (flow, det, mix: data loaded once; finished runs skipped), then eval
     det, flow, mix. det goes first because it is the cheap baseline (~0.05 GPU-h per p) that every
     comparison needs. A complete p0.15 row exists before p0 starts.
  2. **Inside an eval phase:** pair-major order with cells innermost. A job cut short then still has
     every cell on the same pairs (paired comparisons stay valid on the subset).
  3. **main-s0 reuses det and mix p0.15** from `runs/train-p0.15-s0-es` (final by patience). Every other
     head is trained in `runs/main-s<seed>/train`.
  4. **`main-s1` and `main-s1-lite` share the run dir `runs/main-s1`:** either job resumes the other. If
     lite runs first, `main-s1` later adds only p0.05.
  5. **Seeds:** training seed k = eval seed k = the base seed of kick seeds and CEM seeds; the reference
     row's seeds 0 and 1 match. `grid/episodes.jsonl` records `train_seed`, `ckpt` and `chosen_epoch`.
  6. **Preflight:** each GPU job writes and deletes a 1.5 GB probe file and aborts if that fails (storage
     incident below).
- **H3 (Claude's design, CPU worker).**
  - Items = (state, plan):
    - **Source:** our seed-0 pairs 0-49 (not main-grid pairs), with the actions the pretrained LeWM
      executed at p = 0 in the kick check.
    - **Segment 0:** start state + first 25 actions (= its first plan, the same in every condition).
    - **Segment 1:** the state after replaying those at p = 0 + the next 25 actions, if the episode
      lasted 50 steps.
  - **Truth:** 32 kicked rollouts per item at p = 0.15, 0.05 and 0 (medium kicks; seeds per item and
    rollout). The final frame is encoded by the frozen encoder; cost = ||y - z_goal||^2 with the planner's
    goal latent.
  - **Prediction:** `RiskCostModel.predict_final`, the planner's own rollout (factored out of `get_cost`;
    `tests/test_risk_cost.py` still passes). S = 32 and S = 8, noise seeded per item.
  - **Scores per head:** energy score (and a truth-split reference: half the true outcomes predicting
    the other half), coverage of the central 80% predicted cost interval, and Spearman of predicted vs
    realized cost std across items. Bootstrap CIs over items.
  - det: coverage ~0 and Spearman undefined by construction (S = 1).
  - Code: `cvar/calibration/truth.py`, `cvar/calibration/score.py`.
- **SU this week** (Mon Nov 30 on; the dashboard is down, so this is from the ledger).
  - **Low, ~0.6 SU:** only running time is billed. The 14:13 run 7 min off-peak; the 15:28 run 36 min
    (32 off-peak, 4 peak); the ref run 18:14-18:27 peak.
  - **High, ~3.7 SU:** stuck Init pods bill from launch (13:14, 13:24 and 14:07: <= 59 min off-peak),
    and finished pods bill until deleted (the training pod sat Completed 16:05-18:05 at peak, 2.0 SU;
    the ref pod until ~19:00).
  - So 6.3-9.4 SU are left.
  - **Plans, off-peak, with the 1.25x buffer** (`results/phase0/su_plan.md`):
    - main-s0 + main-s1 + ablate: 7.7-12.3 SU.
    - main-s0 + main-s1-lite + ablate: 6.5-10.2 SU.
- Effect on proposal: the final report date moves to Dec 3 (presentation). Seed 1 is back. alpha
  {0.1, 0.5} and n_euler = 1 appear only as a small p0.15 ablation.

## 2026-11-30: Pods stuck in Init on one node; CVL_NODE / CVL_GPU; submit_at.sh; storage quota

- **Node fault.** Node n54 (full hostname kept out of the public repo, rule 10) fails to mount the
  course workspace: `FailedMount`, NFS "No route to host".
  - Pods scheduled there sit in `Init:0/1`, hold the namespace's only GPU and may bill.
  - It hit the collect job (Nov 29 12:42), probably the Nov 29 14:17 ref launch, and the Nov 30 13:14,
    13:24 and 14:07 training launches (n54 where checked; the ledger is annotated).
- **Rohan added (commit caf62fb)** two optional environment variables to `scripts/submit_job.sh`,
  passed to launch.sh:
  - `CVL_NODE=<node>` (`-n`) pins a node.
  - `CVL_GPU=<model>` (`-v`, e.g. `a5000`) picks the GPU model.
  - The A5000 is what we measured (A30 get_cost is ~1.8x slower at S = 8). Recorded in the gpu-job skill.
- **`scripts/submit_at.sh HH:MM jobs/queue/<job>.sh [models...] [--dry-run]`** (written by Claude at
  Rohan's request; Rohan runs it, Claude never does):
  - Checks the SSH connection.
  - Waits until HH:MM Pacific with a keepalive every 15 min, so the shared connection doesn't idle out.
  - Deletes Succeeded/Failed cvl-* GPU pods; aborts if one is Running or Pending.
  - Submits with `echo y | CVL_GPU=<model> scripts/submit_job.sh`.
  - After 4 min checks the pod:
    - Running: done.
    - Pending + OnDemandLeaseDenied: stop, out of SU, no retry.
    - Otherwise: delete it, move the job back to the queue, note it in the ledger row, and retry with
      the next model (default a5000 then a30), at most 3 tries.
  - Logs to git-ignored `logs/submit_at-<job>.log`.
  - Claude did not run it, not even `--dry-run` (that touches the cluster): Rohan should run `--dry-run`
    once first.
- **Storage incident (2026-11-30 ~18:26).** `~/private` hit its quota ("Disk quota exceeded"; ~23 GB
  used, quota apparently ~25 GB).
  - Most of it is not this project: `repro-project` 14 GB, `vla-project` 6.3 GB.
  - Ours: `cvar-lewm` 2.8 GB (mostly Claude's smoke runs), `stablewm` 1.4 GB.
  - Effects:
    - The ref job's episode log stopped at 426/600 (18:27).
    - The main-jobs smoke test died twice.
  - Claude deleted its `runs/smoke-*` model files (allowed by rule 8), bringing `runs/` to 281 MB.
  - Writes then worked only intermittently.
  - Tonight's jobs need ~1 GB each (final.pt ~50 MB per run; capped flow runs keep ckpt + best ~200 MB).
  - Rohan decides what to free elsewhere.
  - Smoke tests now delete their model files when done.

## 2026-11-30 (evening): Epoch cap 40 for all heads; keep the checkpoint of capped runs; one job for the rest

- **Evidence: `train-heads-p015-s0`, submitted 15:28.** Numbers below are from
  `runs/train-p0.15-s0-es/*/done.json`, A5000; det and mix were cross-checked against Rohan's log reading.

  | head | chosen epoch | val_loss: chosen vs step 0 | epochs run | median step |
  |---|---|---|---|---|
  | det | 2 | 0.0689 vs 0.0787 | 5 (patience) | 15.7 ms |
  | mix | 6 | 1.724 vs 2.161 | 9 (patience) | 16.1 ms |
  | flow | 20 | 0.312 vs 1.957 | 20 (cap) | 20.0 ms |

  - flow never stopped improving: val 0.684 at epoch 1, 0.355 at epoch 8, 0.323 at epoch 15, still about
    1% per epoch.
  - flow's mean-of-8 one-step MSE (`val_mse_sum_last`) rose 15.2 -> 16.0 from epoch 8 to 15 while the FM
    loss fell. That is the learned spread entering the 8-sample mean (about tr(Sigma)/8). **Never use
    that column for selection**: selection uses each head's own val_loss.
- **Rohan's decisions:**
  - **Cap = 40 epochs for all heads**, with the same patience 3 and the same best-val rule.
  - det and mix at p0.15 stopped by patience well before epoch 20, so the new cap gives the same
    result: no rerun. They are final in `runs/train-p0.15-s0-es`.
  - flow p0.15 is rerun under the new cap.
  - **Keep the full checkpoint (with optimizer) of any run that ends at the cap**, so it can be
    continued later.
  - **One job for Tue Dec 1 off-peak:** flow p0.15, plus det/mix/flow at p = 0 and p = 0.05, all with
    the 40-epoch cap.
  - Re-plan the main grid's SU with the A5000 rollout timings (`su_plan.py`).
  - The reference row goes back into `jobs/queue/` tonight, to be submitted with `CVL_GPU=a5000`.
- **Implementation:**
  - **Trainer:** `--epochs` defaults to 40 (smoke: 8).
    - A run that ends without a patience stop saves its full state at the cap into `ckpt/` and keeps
      it, along with `best.pt`. `done.json` records `kept_ckpt_for_extend`.
    - A run stopped by patience still removes `ckpt/` and `best.pt`.
    - **`--extend --epochs <more>`** continues a capped run:
      - It applies only when done.json says `stopped_early: false` and ckpt/ and best.pt exist.
      - It renames `done.json` / `final.pt` to `done_e<old>.json` / `final_e<old>.pt` and resumes from
        the cap with the early-stopping state intact.
      - Without `--extend`, a finished run is skipped as before.
    - The flow p0.15 run from 15:28 ended at its 20-epoch cap under the old code, which deleted its
      checkpoint, so it cannot be extended. Hence the rerun from scratch, with the same data order and
      seeds.
  - **Job `jobs/queue/train-heads-s0-cap40.sh`:** run root `runs/train-s0-cap40`, phases flow p0.15,
    then p0, then p0.05. SU: ~3.6 GPU-h expected (flow to the cap; det and mix as at p0.15), which is
    ~1.8 SU off-peak. The worst case, all 40 epochs, exceeds the pod runtime limit; the job resumes on
    resubmission.
  - **Tests:** `tests/train_heads_cap40.sh` (job smoke, bit-exact `--extend` vs a straight run,
    job-level SIGTERM). Results are in the job header.
  - **su_plan.py:** planning cost now comes from the A5000 rollout timings.
    - Fit through det (S = 1) and mix (S = 8); the velocity-MLP fraction f is solved from flow (0.022,
      replacing the assumed 0.1).
    - Per get_cost it adds the A30 fit's intercept for encoding (upper bound).
    - Training cost uses measured seconds per epoch.
    - Main grid at S = 8: 2.7 GPU-h, ~1.8 SU off-peak, 2.5 pessimistic. That assumes the eval jobs run
      on an A5000; get_cost on an A30 is ~1.8x slower at S = 8.
- Effect on proposal: none.

## 2026-11-30: Head training: <= 20 epochs, early stopping on val, best-val weights (all heads)

- **Evidence (Rohan, 2026-11-30).** The 14:13 submission of `train-heads-p015-s0` (100-epoch recipe,
  run dir `train-p0.15-s0`) ran ~3 det epochs before Rohan stopped it (pod deleted ~14:20).
  - Measured on an A5000: **17.1 ms/step**, 2.3x su_plan's 7.5 ms. 100 epochs would be ~1.55 h per head,
    ~4.7 h and ~4 SU for the job.
  - det val_loss was flat from epoch 1 (0.06931, 0.06890, 0.06956) while train loss kept falling
    (0.080 -> 0.066). We fine-tune a pretrained trunk, so 100 epochs mostly overfits.
- **Rohan's decision. New recipe, identical for det, mix and flow and for every p (including the
  p = 0 / 0.05 job):**
  - At most 20 epochs, with validation after every epoch.
  - Early stopping with patience 3: stop once 3 consecutive epochs fail to beat the best val_loss.
  - The final weights are the best-val epoch's checkpoint.
  - Every val loss uses fixed draws, so epochs are comparable.
  - The chosen epoch is logged per head, and all three heads start fresh.
- **How it is implemented** (`cvar/predictors/train_heads.py`, now the trainer's defaults
  `--epochs 20 --patience 3`, so any job gets it):
  - **Fixed draws:** every validation creates a new generator seeded `10000 + seed` and walks the same
    20,000 val windows in the same order. Flow's tau and eps, the flow mean's 8 eps and the mixture
    have identical draws at every epoch, independent of the training RNG. Checked on real data (below).
  - **Best weights:** when an epoch's val_loss improves, its weights go to `best.pt` (atomic).
    `final.pt` = best.pt + meta; then `ckpt/` and `best.pt` are deleted.
  - The early-stopping state (best, best epoch, bad-epoch count) is part of the resume checkpoint.
  - **Logged** in `done.json`, `final.pt` meta, a `metrics.jsonl` row and the log line "CHOSEN epoch":
    chosen_epoch, best_val_loss, epochs_run, stopped_early, and val_loss_step0.
- **Claude's choices within that (open to change):**
  1. Candidates are epochs 1..20. The step-0 weights (pretrained-equivalent for det) are not a
     candidate, but their val_loss is logged next to the chosen one.
  2. "Improve" means strictly lower val_loss (no min-delta).
  3. If the val set is empty (smoke data only), NaN counts as an improvement, so the last epoch is kept.
- **Job:** `jobs/queue/train-heads-p015-s0.sh`, requeued with a fresh run dir `train-p0.15-s0-es`.
  The old `train-p0.15-s0` dir stays as the timing record. SU estimate re-done from 17.1 ms/step:
  ~0.7 GPU-h expected, 1.5 worst case (20 epochs every head); est_hours 1.5.
- Effect on proposal: none (training length was never promised). su_plan's training items assumed
  100 epochs at 7.5 ms/step: rerun it with the measured numbers after this job.

## 2026-11-29: Head training recipe and the choices Claude made (for Rohan's review)

- Code: `cvar/predictors/heads.py` (trunk + det / mix / flow), `train_heads.py`, `step0_check.py`;
  job `jobs/queue/train-heads-p015-s0.sh`. Tests: `tests/test_heads.py` (9), `tests/train_heads_resume.sh`.
- **From upstream / earlier decisions (not new):** LeWM's windows (history 3, frameskip 5, 10-d action
  blocks, loss on all 3 causal positions, mean over elements as in `train.py`); AdamW lr 5e-5, wd 1e-3,
  batch 128, grad clip 1.0, bf16 autocast on CUDA; 100 epochs (the su_plan assumption); trunk init and
  BN handling (entry below); flow MLP = MAR's SimpleMLPAdaLN at width 192, 3 blocks (827,520 params).
- **Step 0 measured (CPU worker):** the deterministic head before training gives one-step MSE
  1.592435 on zspace_check's 3,101 held-out windows; pretrained LeWM's `predict` gives 1.592435 on the
  same windows (|difference| 7e-12; max prediction difference 1.4e-6). Parameter totals measured
  equal to the plan: det 11,777,390; mix 12,038,326; flow 12,567,854.
- **Claude's choices, open to change:**
  1. Mixture all-heads weight `LAMBDA_ALL = 0.01` (on the mean error over the 8 readouts) and
     classifier weight 1.0. The classifier sees `h` **detached**, so the trunk is trained by regression
     only, as in the other two heads.
  2. Flow: MAR's zero-init of the AdaLN modulations and the output layer, so v = 0 at step 0 (a sample
     is then pure noise until training moves it); tau embedded as tau x 1000 with 256 sinusoidal
     frequencies; Euler sampling from tau = 0 to 1.
  3. Validation = episodes with `ep_index % 20 == 3` (5%; the same episodes at every p). Logged at step
     0 and every epoch: the head's own loss and the one-step squared error (sum over 192 dims, last
     position) of the head's mean prediction (flow: mean of 8 samples).
  4. Same data order for every head (permutation per epoch from `default_rng([seed, epoch])`), so heads
     are compared on identical batches; head-specific noise from a generator seeded (seed, head).
  5. Checkpoints keep only the newest (about 150 MB with Adam state) and are deleted when a run writes
     `final.pt` (weights only, ~50 MB); they exist only for resume.
- Effect on proposal: none.

## 2026-11-29: Replan to a Dec 10 final report; seed 0 is the core

- **Rohan's decisions (2026-11-29).** UCSD's quarter ends Sat Dec 12 (finals Dec 5-12); plan for a
  final report on **Thu Dec 10** until the date is confirmed.
  - **Keep:** 3 heads x {mean, mean+std, CVaR_0.25} x p in {0, 0.05, 0.15}, **seed 0**, pairs
    100-199; the pretrained reference row; H3 calibration on CPU.
  - **Optional if time:** flow n_euler in {1, 4} at p = 0.15. The main grid's flow cells use
    n_euler = 4 (the setting `su_plan.py` and the head design assume), so the optional run adds
    n_euler = 1 and compares it with those cells.
  - **Cut:** TwoRoom; drag-and-mass (`randomize_physics`); beta and S sweeps; the compute-matched
    control; seed 1.
  - **No separate timing job:** the first training job (seed 0, all three heads at p = 0.15) logs
    per-step time and is the training-time measurement; the remaining 6 runs are sized from it.
- **Today's GPU order (week C's SU expire at midnight; off-peak until 16:00):** eviction test (Rohan
  deletes the pod at 10 episodes, then resubmits), then Claude checks the pairs 50-99 replication,
  then collection, then the reference row.
- **The reference row keeps eval seeds 0 and 1** (600 episodes, `jobs/queue/ref-pretrained-pusht.sh`
  as smoke-tested; 0.24 SU). Comparisons with the heads use its seed-0 episodes (paired with the
  heads' seed 0); the seed-1 episodes are reported next to them.
- **What one seed changes:** "2 seeds" in the 2026-11-14 protocol becomes seed 0. Every cell is 100
  episodes, one per pair, so the pair bootstrap reduces to the ordinary bootstrap over episodes; the
  same code handles the reference row's 2 seeds per pair. CIs get wider (about sqrt(2) for the same
  per-episode variance). The variation across training seeds is no longer measured: a head
  difference is a difference between two trained models, not between two training recipes.
- SU (`results/phase0/su_plan.md`, regenerated): core plan 8.3 SU expected, 14.1 pessimistic. Week
  D is 7.6 expected / 13.1 pessimistic of 10, so in the pessimistic case the main grid spills into
  Dec 7-9.
- Not on either list (open): alpha in {0.1, 0.5}, n_euler in {2, 8}. Not planned.
- Effect on proposal: the proposal promised 2 seeds, TwoRoom and the beta/S/alpha ablations. The
  report states the cuts and the reason (time to the end of the quarter).

## 2026-11-29: Trunk boundary approved: trunk = action_encoder + ARPredictor + pred_proj

- **Rohan's decision (2026-11-29)**, approving the proposal of 2026-11-14 (entry below). The trunk is
  LeWM's whole predictor path, `action_encoder` + `ARPredictor` + `pred_proj` (11,740,334 params),
  **all from the pretrained weights**, for all three heads. Its output `h_t` is LeWM's own prediction
  of z_{t+1}, so it is in z-space and the identity inits below mean what they say.
- **Deterministic readout:** `W = I, b = 0`. **Step-0 test** (unit test, CPU worker): before any
  training, the deterministic head reproduces pretrained LeWM, on the same held-out windows as
  `zspace_check.py` (`results/phase0/zspace_check.json`): one-step MSE against the encoder's true
  z_{t+1} **= 1.59** (squared error summed over 192 dims), and predictions equal to pretrained
  `predict` up to float tolerance.
- **Mixture readouts:** each of the K = 8 readouts starts at `I + N(0, 0.0065^2)` (elementwise noise
  on W, b = 0), mixture logits 0 (uniform weights). The noise is just enough for winner-take-all to
  split the heads; each readout starts near pretrained LeWM.
- **Flow:** the velocity MLP is conditioned on `h_t` (entry 2026-11-14 "Predictor heads share one trunk").
- **BatchNorm.** `pred_proj` is Linear-BN-GELU-Linear. Train and eval are handled **identically for
  all three heads**: training calls `model.train()` (BN uses batch statistics and updates its
  running statistics, with the same momentum and batch size for every head); everything else
  (planning, calibration, the step-0 test, validation loss) runs in `model.eval()`, which uses the running
  statistics. The flow head's Euler steps rerun only the MLP (no BN), so the trunk's mode is the same
  whatever the head samples. Planning in train mode would make a candidate's cost depend on the
  other candidates in its batch, which would also break common random numbers.
- Parameter totals (to be confirmed by the unit test): deterministic 11,777,390; mixture 12,038,326
  (+2.2%); flow 12,567,854 (+6.7%). All within 10%.
- Effect on proposal: none. The deterministic head at step 0 *is* pretrained LeWM; training on our
  stochastic data is what distinguishes it from the reference row.

## 2026-11-14: Head decisions: K = 8, trunk from pretrained weights, one head per p; trunk boundary (approved 2026-11-29, entry above)

- **Rohan's decisions (2026-11-14):**
  1. Mixture **K = 8**, no tuning.
  2. The **trunk starts from the pretrained predictor weights** for all three heads. If the trunk's
     192-d output is already in z-space, the deterministic readout starts at the identity (so that
     head starts exactly at pretrained LeWM), and the mixture readouts start near the identity with
     small noise, so winner-take-all can split them.
  3. **One head per p: 18 runs** (3 heads x 3 p x 2 seeds). A pooled model can't tell p apart: its
     spread would be too wide at p = 0 and too narrow at p = 0.15, which biases H1 at p = 0 and
     breaks H3. Several runs are packed per job, each job under 12 h and resumable per run.
- **Measured: ARPredictor's output h is not in z-space** (`cvar/predictors/zspace_check.py`,
  `results/phase0/zspace_check.json`; CPU worker; upstream's 50 eval episodes, 6,062 LeWM training
  windows (history 3, frameskip 5) with stored frames; linear fit on 25 episodes, scored on the other 25,
  3,101 windows). One-step error against the encoder's true z_{t+1}, squared error summed over 192 dims:

  | readout of h | MSE | R^2 |
  |---|---|---|
  | `pred_proj(h)` (pretrained LeWM) | 1.59 | 0.992 |
  | identity, h itself | 135.5 | 0.30 |
  | best linear map h -> pred_proj(h) | 41.1 | 0.79 |
  | no-change baseline z_t | 39.2 | 0.80 |

  LeWM's `predict` maps h through `pred_proj` (Linear-BN-GELU-Linear, 792,768 params), and that MLP
  matters: no linear readout on h beats copying z_t. So with the trunk = action_encoder + ARPredictor
  (entry below), the identity init doesn't apply, and a linear deterministic head would start far
  from pretrained LeWM.
- **Proposed fix (awaiting Rohan; no head code until confirmed): put `pred_proj` inside the trunk.**
  Trunk = action_encoder + ARPredictor + pred_proj (= LeWM's whole predictor path, 11,740,334 params,
  all from pretrained weights). Its output `h_t = pred_proj(...)` is LeWM's predicted z_{t+1}, in
  z-space by training. Then Rohan's init applies as written:
  - deterministic: `W = I, b = 0` -> exactly pretrained LeWM at step 0; total 11,777,390;
  - mixture: 8 readouts `I + N(0, sigma^2)` with small sigma, mixture logits 0 (uniform); total
    12,038,326 (+2.2%);
  - flow: the velocity MLP conditioned on `h_t` (its z-space prediction), 827,520; total 12,567,854
    (+6.7%). All within 10%. The planning cost model is unchanged: pred_proj was already inside the
    timed get_cost.

## 2026-11-14: SU plan for weeks B-F (front-loaded; first training job is the checkpoint)

- `results/phase0/su_plan.md` (`cvar/eval/su_plan.py`, from the A30 timings and the kick-check logs).
  10 SU per week, no carry-over, 12 h per job, everything off-peak (0.5 SU per GPU-h), x1.25 buffer.
  Expected / pessimistic SU (pessimistic = 2 plan calls in every episode and training 2x the estimate):

  | week | what | SU expected | pessimistic |
  |---|---|---|---|
  | A (expires Mon Nov 16) | eviction test; pretrained reference row | 0.4 | 0.6 |
  | B | collect main grid; train 3 heads x 3 p x seeds 0 and 1 (18 runs) | 8.4 | 16.5 |
  | C | main grid, both seeds (S = 8) | 7.1 | 10.1 |
  | D | ablations (flow, p = 0.15); randomize_physics collect + train; H3 on CPU | 8.4 | 13.4 |
  | E | randomize_physics eval; TwoRoom collect + train | 7.5 | 13.6 |
  | F | TwoRoom eval | 3.3 | 4.7 |

  B-F: 34.7 SU expected, 58.3 pessimistic, of 50.
- Front-loaded because unused SU expire weekly. Training dominates and is **not measured**: 0.68 GPU-h
  per run (0.75 flow) is extrapolated from get_cost inference timings (3 x forward per window, 100
  epochs). The first training job times it, and the real flow head's get_cost. Rule: if training costs
  more than ~1.3x the estimate, seed 1 training moves to C, and the cut list applies from the top
  (TwoRoom first, then randomize_physics, then the beta sweep, then the S ablation).
- Per (head, cost) run at S = 8: deterministic 0.31 GPU-h, mixture 1.51, flow 2.06 (flow P = 1.4 S with
  the velocity MLP at 0.1 of a trunk pass, entry below). The main grid at S = 8 is 7.0 SU (10.0
  pessimistic). TwoRoom uses PushT numbers as a proxy.

## 2026-11-14: Main-grid eval protocol (pairs, seeds, CIs); pretrained-LeWM reference row

- **Pairs:** our seed-0 pairs **100-199** (`expert_eval_states.npz`, set `ours`), the same 100 in every
  cell. They are held out from every Phase 0 decision: pairs 0-49 chose the kick size and 50-99
  replicate that choice. Every eval pair's dataset episode is excluded from the training data. Start and goal frames are
  rendered from the stored states (as in the kick check).
- **"2 seeds"** = seed k in {0, 1}. Seed k means (a) every trained head's **training seed** k (init and
  data order), and (b) **eval seed** k, the base seed of the per-pair kick seeds
  (`kick_seed(k, pair_uid)`) and of the CEM seeds (`plan_seed(k, pair_uid, call)`). Within a seed,
  every head, cost and p sees the same kick draws and CEM noise for a pair (paired comparisons; kicks
  at p = 0.05 are a subset of those at p = 0.15). Across seeds both the model and the noise change.
  Each cell = 2 x 100 = 200 episodes. The pretrained LeWM has one set of weights, so its 2 seeds are
  eval seeds only.
- **Main grid S = 8** (Rohan, 2026-11-14): at S = 4, CVaR_0.25 is the max of 4 samples
  (ceil(0.25 x 4) = 1); at S = 8 it is the mean of the 2 largest. The S ablation (4, 16) runs at p = 0.15.
- **Deterministic head (S = 1):** mean, mean+std and CVaR give identical plans (one sample: std 0,
  CVaR = mean), so it **runs once** and the same episodes are reported in all three cost columns
  (Rohan, 2026-11-14), marked as such in the tables. Same for the pretrained reference row.
- **Planner:** upstream's CEM settings and 25-step replan (entry 2026-11-13), CRN as in the kick check.
- **CIs (approved by Rohan 2026-11-14; spec section 5 updated):** the 2 episodes of a pair (seeds 0, 1) share a start and goal, so they are not
  independent. The bootstrap resamples **pairs** (100 clusters, both seeds of a pair together; 10,000
  resamples, fixed seed). Paired differences (CVaR - mean, flow - deterministic, p0 - p0.15) are
  bootstrapped the same way, on per-pair differences (mean over the pair's seeds in cell A minus the
  same in cell B). Per-seed rates are reported next to the pooled cell. Wilson intervals appear only
  as a labeled reference.
- **Kick-check pairs 0-99 can't serve as the pretrained reference row:** (1) they are on different
  pairs from the main grid, so the row wouldn't be paired with the heads; (2) they have one eval
  seed, not 2; (3) pairs 0-49 picked the kick size by a rule on this very model's drop at p = 0.15,
  so a reference row on them is selected to show a drop. They stay reported as the kick-check result.
  The row is a separate job instead: `jobs/queue/ref-pretrained-pusht.sh`
  (`closed_loop.py --phase reference`, 600 episodes, ~0.24 SU off-peak), queued for this weekend's
  expiring SU, after the eviction test (1 GPU at a time).

## 2026-11-14: Predictor heads share one trunk; flow = small velocity MLP on the trunk output (MAR-style)

- **Design (Rohan, 2026-11-14; before any head code).** All three heads use the same trunk architecture,
  LeWM's predictor: `action_encoder` + `ARPredictor`, 6 AdaLN-zero blocks, dim 192, history 3. The
  trunk maps `(z_{t-2:t}, a_t)` to `h_t` (192-d). The heads differ only in the output head on `h_t`:
  - **deterministic:** one linear readout `W h_t + b` -> `z_{t+1}` (192 x 192 + 192 = 37,056 params);
  - **mixture:** K linear readouts + mixture weights `softmax(W_pi h_t)`, trained winner-take-all with
    the small all-heads term and a weight classifier (spec section 3);
  - **flow:** a small velocity MLP `v(z^tau, tau; h_t)` conditioned on `h_t`, as in MAR's diffusion
    head: residual MLP blocks with AdaLN from `h_t` + a tau embedding. Sampling: `z^0 = eps`, then
    n_euler steps `z <- z + v / n_euler`. **Euler steps rerun only the MLP**; the trunk runs once per
    sample and rollout step.
- **Parameter counts within 10%** (measured by a unit test once the code exists). Trunk = 10,791,360
  (ARPredictor) + 156,206 (action_encoder) = 10,947,566 (`results/phase0/pretrained_cpu.json`).
  Planned totals: deterministic 10,984,622; mixture at K = 8: + 8 x 37,056 + 1,544 = 11,245,558 (+2.4%);
  flow with a width-192, 3-block MLP (input, h and tau embeddings + 3 x 185,280 + final AdaLN layer
  = 827,520) = 11,775,086 (+7.2%), about the size of upstream's MLP readout `pred_proj` (792,768). The
  flow MLP must stay under 1,135,518 params for the 10% bound.
- **Cost model for planning:** P (trunk-pass equivalents per candidate) = 1 (deterministic), S (mixture),
  S (1 + 0.1 n_euler) for flow, assuming one MLP pass costs 10% of a trunk pass (`su_plan.py --mlp-frac`).
  Re-time with the real head on the GPU (the first training job) and rerun `su_plan.py`.
- Open items (1)-(3) were decided by Rohan, and the trunk boundary needs revising: entry above,
  "Head decisions".
- Effect on proposal: none in substance. The proposal says "matched parameter counts" and doesn't fix the
  architecture. The deterministic baseline uses a linear readout instead of upstream's MLP `pred_proj`;
  the pretrained LeWM (with `pred_proj`) stays as the reference row.

## 2026-11-13: Main grid keeps upstream's replan interval (every 25 env steps)

- Rohan's decision. Horizon 5 = receding horizon 5 blocks x action_block 5, so the planner replans
  only when its 25-step buffer is empty: at most 2 plan calls in the 50-step budget (measured 1.48 per
  episode in the kick check, since successful episodes end early). Same for every head and cost, so
  the comparison with upstream LeWM stays like for like. Not tuned for the stochastic env.

## 2026-11-13: Kick size = medium (5-20 px, +-10 deg), by the confirmed rule on pairs 0-49

- Closed-loop check, `smoke-eval-pusht` (A30), pretrained LeWM, our seed-0 pairs 0-49, paired seeds
  (`results/phase0/kickcheck/summary.md`; report-results verifier PASS; independent recomputation:
  rates exact, Wilson bounds within 1e-9):

  | condition | success [95% Wilson] | paired drop vs p0 [95% CI over pairs] |
  |---|---|---|
  | p0 | 0.88 [0.76, 0.94] | - |
  | p0.15 medium | 0.56 [0.42, 0.69] | +0.32 [+0.18, +0.48] |
  | p0.15 large | 0.28 [0.18, 0.42] | +0.60 [+0.46, +0.74] |

- Rule: **medium wins as the smallest kick size that qualifies** (drop 0.32 >= 0.10, CI excludes 0,
  success 0.56 >= 0.30), so large is not considered further (for the record, it would have failed
  the floor: 0.28 < 0.30). **Medium is the kick size for data collection** (confirmed by Rohan
  2026-11-13 after rechecking the Wilson intervals and drops), subject to the pairs 50-99
  replication (entry below): if the rule picks differently there, flag and wait.
- Also measured: planner CRN held exactly on the GPU (first-plan actions identical across all 5
  conditions for all 50 pairs; the pair-0 repeat was identical); realized kicks at p0.15 medium:
  0.158 fired / 0.122 full-size per step (77% of fired land at full size, closed loop).

## 2026-11-13: Kick-size decision data: pairs 0-49 decide; pairs 50-99 are a replication only

- The kick-size rule (entry "Kick ranges", confirmed earlier today) is applied to **our seed-0 pairs
  0-49 from `smoke-eval-pusht`**, as designed before that job ran.
- Pairs 50-99 from the eviction test (`evict-test-eval-pusht`) are a **replication**: reported
  separately, **never pooled** with 0-49 for this decision. If the rule applied to 50-99 alone would
  pick a different kick size, Claude flags it and waits for Rohan before any data collection.
- Timing, for the record: Rohan asked for this entry before any smoke-job result was read, but the
  request arrived after Claude had already pulled and read the 0-49 results. The 0-49 analysis
  itself (rule, conditions, pairs) was fixed before the job ran; this entry adds only the 50-99
  policy, which is fixed before any 50-99 data exists.

## 2026-11-13: GPU pod command execs the job script (Rohan's change to the submit script)

- The batch pod's command is now `bash -c "mkdir -p <root>/jobs/logs && exec bash <job> > <log> 2>&1"`
  (before: no `exec`). Without `exec`, a SIGTERM that reaches only the outer bash (an eviction signals
  the container's main process) kills it and the job script never sees it; with `exec` the job
  script *is* that process, so its trap forwards TERM to the running phase (entry below), which
  stops between episodes and exits 75.
- Signal path checked (2026-11-13, running pod `cvl-smoke-eval-pusht` + the worker's identical image):
  PID 1 is `tini -- initenv-createhomedir.sh bash -c "... && exec bash <job> ..."`. tini forwards
  TERM to its child; `initenv-createhomedir.sh` ends in `exec "$@"` and `bash -c` ends in `exec`, so
  that child is the job script itself.
- Not yet tested on a real pod: before the first multi-hour GPU job, run an eviction test (delete the
  pod mid-run; expect `exit 75` / "interrupted" in env.txt and log.txt, and a clean resume with no
  duplicate episodes on resubmit). Plan in `docs/EXPERIMENTS.md` (Phase 0, open items).

## 2026-11-13: Block-8 GPU smoke job: closed-loop eval design, deviations from eval.py, measured checks

- **Job** `jobs/queue/smoke-eval-pusht.sh`, three resumable phases in this order (a failed phase
  doesn't stop the next; an interrupt exits 75): (1) timing (`cvar/eval/gpu_timing.py`), (2) the
  10-episode upstream eval, (3) the closed-loop kick check (`cvar/eval/closed_loop.py`, 250
  episodes, then `drift.json`). Analysis: `cvar/eval/kick_check_report.py` (Wilson CIs, paired drop,
  the rule) and report-results per phase.
- **Kept from eval.py:** each episode is run by upstream's own `World._evaluate_from_dataset`
  (callables, start/goal injection, goal frame re-injected each step, success = `terminated` at any
  step, 50-step budget), `WorldModelPolicy`, CEM and plan settings read from `config/eval/`, expert
  scaler stats, eval.py's image transform, `interpolate_pos_encoding = True`.
- **Replanning, measured:** the policy replans only when its action buffer is empty, so with horizon 5 =
  receding horizon 5 blocks x action_block 5 it **replans every 25 env steps**: at most 2 plan calls
  per 50-step episode, and warm start never applies (nothing is left over). Every episode logs
  `replan_env_steps` / `env_steps_between_replans` (CPU smoke: [25] in every episode).
- **Deviations** (all identical across conditions, so none biases a paired comparison):
  1. one env per episode instead of 50 envs in one batch (resumable, per-pair seeds; CEM plans
     each env separately anyway);
  2. CEM noise from `CRNCEMSolver`, reseeded per (pair, plan call) (entry above);
  3. kick check only: our seed-0 pairs have no stored frames, so the start and goal frames are
     rendered from the stored state with `_set_state` (`cvar/data/render_check.py`,
     `results/phase0/render_check.json`): over the 6,812 kept dataset frames no render is
     pixel-identical (median mean |diff| 0.46 / 255, ~15% of pixels differ), but in the encoder's
     latent space the median squared distance to the dataset frame is 0.38, which is 0.29 of one env
     step's latent change (median 1.37) and ~0.1% of the median start-goal distance (332). The
     upstream phase uses the dataset's own frames;
  4. the base env's reset is seeded with the pair's kick seed (`seed_next_reset`): upstream resets it
     unseeded, which only randomizes a goal pose that `_set_goal_state` overwrites, but steps physics
     from it, leaving pymunk contact state that changed a kick's backoff in a test.
- **CRN verified on CPU** (`tests/test_closed_loop.py`, smoke `drift.json`): same pair + seeds give
  identical actions on two runs; the first plan's 25 actions are identical across all 5 conditions.
- **SIGTERM path fixed and tested.** bash doesn't forward SIGTERM to a foreground child, so the job
  runs each phase in the background, forwards TERM, waits for the real exit code, and maps 75/143 to
  "interrupted". Its log `tee` ignores TERM: in the first resume test a group-wide TERM killed tee,
  python's handler died on the broken pipe and the phase exited 1. Retested with TERM to the job
  script only (eviction-like) and to the whole process group: both stop between episodes, exit 75,
  and the rerun completes the remaining episodes with no duplicates. Ported to the gpu-job template.
- **Aggregation:** report-results now has a `kick` cell field; aggregate each phase separately (the
  upstream and kick-check p = 0 cells use different pair sets and the duplicate guard refuses to pool them).

## 2026-11-13: Kick ranges: keep "medium" (5-20 px, +-10 deg), chosen from the block-6 spread study

- **Study** (`cvar/envs/spread_study.py`, figures and table in `results/phase0/spread/`): for each of
  upstream's 50 eval pairs, the expert's own 25 actions from the start state, replayed open-loop with
  the pair's goal (set as eval sets them), under 32 kick seeds, for three kick sizes x
  p in {0, 0.05, 0.15}, plus medium with `randomize_physics` on at p in {0, 0.15}. 17,600 rollouts,
  160 s on one CPU. Success = eval.py's (env `terminated` at any step). CIs bootstrap over the 50
  pairs. Every number was recomputed by separate code (0 mismatches).

  | kicks (translation, rotation) | p = 0 | p = 0.05 | p = 0.15 | median block error at p = 0.15 |
  |---|---|---|---|---|
  | small (2-10 px, +-5 deg) | 1.000 | 0.974 [0.961, 0.986] | 0.904 [0.878, 0.930] | 7.8 px |
  | **medium (5-20 px, +-10 deg)** | 1.000 | 0.854 [0.825, 0.884] | 0.604 [0.559, 0.644] | 16.8 px |
  | large (10-40 px, +-20 deg) | 1.000 | 0.621 [0.587, 0.656] | 0.289 [0.253, 0.325] | 37.1 px |
  | medium + physics on | 0.934 [0.890, 0.973] | - | 0.566 [0.520, 0.613] | 18.1 px |

- **Choice: medium.** At p = 0.15 the median final block error (16.8 px) sits just inside the 20 px
  success radius, so one plan's outcome distribution straddles success/failure: the regime where a
  plan's tail (CVaR) can differ from its mean. Small barely moves p = 0.05 (0.97); large makes p = 0.05
  look like medium p = 0.15 and fails 71% of open-loop plans at p = 0.15.
- **Caveat, and a gate before data collection.** This is open loop. CEM replans every 5 steps and will
  undo many kicks, so closed-loop success will drop less. The kick size is baked into the training
  data, so it must be final before collection. Proposed check: the pretrained deterministic LeWM,
  closed loop, at p = 0.15 medium vs p = 0. If its success at p = 0.15 is inside the p = 0 CI, the
  noise is too weak for the planner and we switch to large. This is a GPU eval (CPU is ~24 s per plan
  call); it can ride on the block-8 smoke job. Rohan decides.
- **Closed-loop check (approved by Rohan 2026-11-13; in the block-8 GPU job, after its timing phase).**
  Pretrained LeWM with upstream's eval config (the job logs the exact env steps between replans);
  50 of our seed-0 eval pairs, the same pairs and kick seeds in every condition; conditions p = 0 once,
  and p in {0.05, 0.15} x kick size in {medium, large} (250 episodes). Reported: success with Wilson
  CIs; the paired drop d = succ(p=0) - succ(p=0.15) per kick size with a bootstrap CI over pairs;
  realized fired/full kick rates.
  **Rule (confirmed by Rohan 2026-11-13):** choose the smallest kick size with d >= 0.10, the
  CI of d excluding 0, and success at p = 0.15 >= 0.30 (no floor effect). If neither size
  qualifies, report and wait.
  **Common random numbers for the planner too (Rohan, 2026-11-13):** the CEM sampler is reseeded per
  (pair, plan-call index) from a fixed base seed, identically in every condition, so d measures the
  kicks and not CEM sampling noise. Seeds are logged. A CPU test checks that the same pair and seeds
  give identical actions on two runs; on GPU any drift is reported, not failed on.
- **Realized kicks** (the kick-rate metric): fired 0.0488 / 0.1488 at p = 0.05 / 0.15 (within 1.1
  binomial SE); full-size 0.035 / 0.107 for medium, i.e. 72% of fired kicks land at full size, 13-14%
  are vetoed (blocked by the agent or a wall at every backoff), the rest are halved. Under the
  contact-heavy weak policy it was ~0.56 p, so the full-size rate depends on the policy, as expected.
- **Replay fidelity (validates the noisy-expert-replay data plan).** At p = 0 the replay is identical
  across seeds and tracks the expert's own recorded states to a median max block deviation of 0.63 px
  over 25 steps (p90 1.79, max 5.78 px); every replay reaches the goal. So replaying expert actions in
  our env reproduces the expert data, and kicked replays differ from it only by the kicks.
- **Physics ranges** (drag 10-50 /s, mass 0.5-2) stay provisional: alone they cost an expert replay
  ~7 points of open-loop success (median error 3.2 px). Those conditions are on hold anyway (quota).
- Effect on proposal: none; it fixed no magnitudes.

## 2026-11-13: Training data for the heads: noisy-expert replay + weak policy (collect + encode on the GPU)

- **Status (Rohan, 2026-11-13):** approved, with three changes. (1) The second transient expert
  download is approved; keep every non-pixel column plus the excluded-episode list so it is never
  downloaded again (done: `$STABLEWM_HOME/pusht/expert_columns.npz`, `cvar/data/extract_expert_columns.py`).
  (2) Build the **3 main-grid conditions first (≈ 1.3 GB)**; the two `randomize_physics` conditions
  wait until Rohan confirms `~/private` space. (3) The block-8 smoke job also times collect-and-encode
  in one GPU pass (env on CPU, frames batched to the encoder on the GPU); Rohan picks GPU vs the free
  CPU path (9.8 h for 3 conditions) from those numbers.
- **Collect + encode on the GPU (Rohan, 2026-11-13, after the smoke job):** one resumable job
  (`jobs/queue/collect-main-grid.sh`, `cvar/data/collect.py`) for the 3 main-grid conditions with
  medium kicks: CVL_NCPU collector processes (env + 224 px render) feed the GPU encoder, not the
  single-process loop (328 steps/s). Expected 0.49-0.75 h -> ~0.25-0.38 SU off-peak; ~1.31 GB on
  `~/private`. Submitted only after the eviction test and its 50-99 replication.
  Replay noise is sigma = 0.2 x the expert action std on all of the noisy half (one level, as planned);
  frames are kept for every 5th episode (20%) as one zlib stream per episode.
- **Latent dtype: stored as float16, computed in float32.** The encoder runs in fp32 (no autocast, on
  CPU or GPU), the result is cast to fp16 once on write, and heads upcast to fp32 on load. fp16 keeps
  11 significant bits (relative rounding error <= 2^-11 ≈ 4.9e-4, max 65,504), so a latent of size
  O(1) moves by ~1e-3 at most, which is expected to be far below the predictor's one-step error.
  The collector checks this per chunk: it logs the max |z - fp32(fp16(z))| and, on a sample, the
  ratio of the fp16 rounding MSE to the pretrained predictor's one-step MSE. If that ratio is above
  1e-2 we switch to fp32 (+0.19 GB per condition).

- Needs: per condition (main grid p in {0, 0.05, 0.15}; secondary `randomize_physics` at p in {0, 0.15}),
  trajectories in the stochastic env whose states look like eval states (eval start/goal pairs are
  expert states), and whose actions cover what CEM proposes (300 Gaussian candidates around the mean,
  so well off the expert action). LeWM trains on windows of history 3 + 1 prediction at frameskip 5
  starting at any row (`config/train/data/pusht.yaml`), so we store **one latent per env step**.
- Measured (`results/phase0/data_probe.json`, CPU worker, 1 process, 4 threads): env 3,373 steps/s
  without rendering, **416 steps/s with the 224 px render**; frozen encoder on CPU **41.7 frames/s**
  (batch 64). Bytes per frame: raw 224 px 150,528; **224 px zlib-compressed in stacks 2,138**; 64 px
  zlib 407; PNG / JPEG-90 at 224 px 6,207 / 4,937; a latent (192 x fp16) 384. PushT frames are mostly
  flat colour.
- Policy options:

  | Option | Matches eval states | Covers CEM's off-expert actions | Cost |
  |---|---|---|---|
  | A. expert replay: expert start state + its action sequence, open loop, kicks on | yes | no | needs expert actions (below) |
  | B. A + Gaussian action noise | near | partly | same |
  | C. WeakPolicy-style random actions near the block | no (contact-heavy) | yes | none |
  | D. CEM with pretrained LeWM, closed loop | yes (on-policy for planners) | yes | ~24 s per plan call on CPU (`pretrained_cpu.json`); thousands of episodes = days of CPU or tens of SU |

- **Recommended: B + C at 3:1**, i.e. 3,000 noisy-expert replays (half with action noise 0, half with
  sigma = 0.2 of the normalized action std) + 1,000 weak-policy episodes per condition, **4,000
  episodes ≈ 492,000 env steps** (median expert length 123). The same start states and env seeds in
  every condition, so the datasets are paired across p (coupled kick draws). Exclude every expert
  episode that holds one of our 1,000 eval pairs or upstream's 50, so training never sees an eval
  episode. Log `info["cvl_kick"]` and `cvl_physics` per step. D is rejected on cost.
- Expert actions: A/B need the expert action sequences and start states, which the eval npz doesn't
  hold. Getting them takes **one more transient download** into the worker's `/tmp` (13.1 GB, ~8 min,
  same script pattern), keeping every non-pixel column (action, state, proprio, episode/step index:
  about 0.14 GB raw) in `$STABLEWM_HOME`. Approved (status above).
- Where: **collect and encode in the free CPU worker**, chunked by 100 episodes (atomic, resumable),
  run through `snapshot_run.sh`. Full frames live only in the worker's `/tmp` until encoded.
  Collection ≈ 0.33 h per condition in one process. CPU encoding ≈ 3.3 h per condition (9.8 h for the
  3 main-grid conditions, 16.4 h for all 5), within the week-B schedule and 0 SU. Switch to a GPU
  encode job only if the block-8 smoke job shows it costs well under 0.1 SU and the schedule is tight.
  The smoke job will time GPU encoding too.
- What we keep per condition (≈ 0.44 GB on the quota): latents for every step, fp16 (0.19 GB); **224 px
  frames, zlib, for a 20% episode subset** (0.21 GB), for the SIGReg encoder fine-tune fallback; we
  keep full resolution instead of low-res because the encoder takes 224 px input and compressed 224 px
  frames cost about as much as raw 64 px ones; states/actions/kick logs (0.04 GB). Main grid ≈ 1.3 GB,
  all 5 conditions ≈ 2.2 GB. Physics conditions held until the `~/private` quota is confirmed.
- Normalization: the pretrained encoder and action encoder use the expert scaler stats (from the npz),
  so every head uses those too. No stats from our data.
- Size knob: if a head's validation loss is still falling with data, double to 8,000 episodes per
  condition. Cost is linear (CPU encode +3.3 h, disk +0.44 GB per condition).
- Effect on proposal: none in substance. The proposal didn't specify the data policy.

## 2026-11-13: Host-specific details stay out of the public repo

- Context: pushing Phase 0 published the cluster username (already in `SETUP.md` /
  `dsmlp.conf.example`), UID, home and NFS export paths and node hostnames in reports and results.
- Choice (Rohan): no force-push. A new commit replaces them with `<user>`, `<uid>`, `<home>`,
  `<node>` (`scripts/redact.py`), so they remain in earlier commits' history. From now on raw audits
  and env dumps go only to git-ignored `docs/local/` or `runs/`. Committed copies are made with
  `redact.py --copy`, and `redact.py --check` runs before every commit (CLAUDE.md rule 10). The
  literal values live in git-ignored `docs/local/redact.txt`, so the checker itself publishes nothing.
  The unredacted pod audit is kept locally as `docs/local/setup-report-pod.raw.txt`.
- Effect on proposal: none.

## 2026-11-13: Realized kick rate is a reported metric, per cell, next to nominal p

- Context: kicks that would push the block into the agent or a wall are scaled back or vetoed
  (2026-11-12 entry), so the noise a policy actually faces depends on how much it stays in
  contact. If one head pushes more, it may face fewer full-size kicks than another at the same p.
- Choice (Rohan): every PushT episode logs `n_steps`, `kicks_fired`, `kicks_full`
  (`episodes.jsonl` contract in the `report-results` skill). Every cell reports
  `fired_rate = sum(kicks_fired)/sum(n_steps)` (should match p) and
  `full_rate = sum(kicks_full)/sum(n_steps)` with an episode-bootstrap CI, next to p.
  `aggregate.py` checks that the heads' `full_rate` CIs overlap within each cell group
  (`kick_check.md`); a mismatch is reported as a confound, not hidden. `verify_summary.py`
  recomputes both rates independently and warns if `fired_rate` is more than 3 binomial SEs from p.
  Spec section 5 updated. The spread study reports the same rates.
- Effect on proposal: none (an added diagnostic).

## 2026-11-13: Pretrained checkpoint: retargeted HF config; transformers < 5

- `quentinll/lewm-pusht` (`config.json` 1,313 B; `weights.pt` 72,290,721 B, sha256 `48938400…5b607`)
  is in `$STABLEWM_HOME/checkpoints/pusht/lewm/`. `cvar/utils/checkpoint.py` rewrites the config's
  Hydra targets (`stable_worldmodel.wm.lewm.*`, missing in swm 0.1.1) to `jepa.JEPA`,
  `module.{ARPredictor,Embedder,MLP}` and keeps the original as `config.hf.json`. Then the stock
  `swm.wm.utils.load_pretrained("pusht/lewm")`, which is what `eval.py policy=pusht/lewm` calls,
  loads it with a strict state-dict match. No upstream file edited.
- **transformers pinned < 5** (`requirements.in`): the weights use transformers-4 ViT parameter
  names. transformers 5.20.2 (first resolution) renamed them, so the strict load failed on all 198
  encoder keys. **datasets >= 3**: with transformers < 5 the resolver fell back to datasets 2.14,
  which breaks `import stable_pretraining.backbone` with current pyarrow. Both are now caught by the
  venv build's import check.
- CPU numbers (`results/phase0/pretrained_cpu.json`, 4 threads, torch 2.11): one plan call with the
  eval config (CEM 300 samples x 30 iterations, top 30, horizon 5) takes a median of 23.9 s (0.80 s per
  `get_cost`). The predictor has 10,791,360 parameters; the predictor path (with action encoder and
  pred_proj) has 11,740,334, which is the budget our heads match.
- Effect on proposal: none.

## 2026-11-13: Ephemeral project venv in each pod's /tmp, built from a lock file

- Context: `~/private` is near its quota (2026-11-12). A CUDA venv is 8.3 GB (mostly the nvidia
  wheels).
- Choice (Rohan): no persistent venv. `scripts/ensure_venv.sh` builds `/tmp/cvl-venv` from
  `requirements.lock.txt` when the pod lacks it, and is a no-op otherwise. uv, its cache and Python
  3.10 live in `/tmp` too. `scripts/withvenv.sh` wraps remote commands; GPU job scripts call
  `ensure_venv.sh` first and log its duration to `env.txt`. A build stamp (lock hash) marks a
  finished venv, and `env.sh` only activates a stamped one. Concurrent callers serialize on a flock.
- Measured (`runs/_bg/venv-builds.tsv`, CPU worker <node>): **cold build from the lock
  (no uv, cache or Python in /tmp, as in a fresh GPU pod) 143 s and 146 s** (packages 118-124 s,
  import check 16-25 s). Warm-cache rebuild 21-41 s; up-to-date check 0.05 s. Disk in /tmp: venv
  8.3 GB + uv cache 8.3 GB + Python 87 MB. Per-job overhead at 146 s = 0.041 GPU-h, i.e. 0.041 SU
  peak / 0.020 SU off-peak on `medium` (spec section 8 rates). GPU nodes may download faster or
  slower; every job logs its own build time in `env.txt`.
- Also learned: `remote.sh` re-syncs the NFS mirror, which replaced `ensure_venv.sh` under a running
  bash ("Stale file handle", build killed). Long-running scripts (`ensure_venv.sh`,
  `fetch_expert_stats.sh`) now re-exec from a private copy in `/tmp`.
- Effect on proposal: none. Adds a fixed per-job overhead to every GPU job's SU cost.

## 2026-11-12: PushT stochasticity = pose kicks; "friction" = ground drag; "mass" = mass at fixed inertia

- Context: what the PushT physics actually does (swm 0.1.1 `envs/pusht/env.py`, measured with
  `cvar/envs/physics_probe.py`, output in `results/phase0/physics_probe.txt`):
  - `space.damping = 0`. pymunk integrates position and then scales velocity by `damping^dt`, so
    a dynamic body keeps velocity for one 0.01 s substep. A 200 px/s velocity kick moves the block
    1.348 px, `apply_impulse(200)` 3.350 px. A velocity impulse is not a usable perturbation.
  - A temporary `velocity_func` held at 200 px/s for 10 substeps moved it 4.785 px instead of
    20 px, so "force during the substeps" isn't clean either.
  - `body.friction = 1` is set on Bodies (a stray Python attribute). All Shape frictions are 0.
    There is **no pivot/gear constraint**, so no `max_force`. Ground friction isn't modelled; it
    is effectively infinite viscous drag via `damping = 0`.
  - The agent is a KINEMATIC body. Block mass x0.25 / x4 with inertia fixed changes the 60-step
    final block position by 84.38 / 174.28 px. **Mass and inertia scaled together: 0.00 px**, an
    exact no-op.
  - Knobs that matter (same probe, final-pose gap vs the unperturbed run): contact friction
    0.3 / 1.0 gives 121.88 / 53.22 px; `damping` 1e-6 / 1e-3 / 0.1 gives 153.48 / 286.35 /
    68.05 px; centre of gravity (10, 0) gives 173.41 px. Scale: two different action seeds end
    142.68-439.02 px apart.
- **Choice: perturbation (`cvar/envs/stochastic_pusht.py`).** Every env step draws, always and in
  this order, `u_t ~ U[0,1)`, `theta_t ~ U[0, 2pi)`, `d_t ~ U[d_lo, d_hi]` px and
  `rho_t ~ U[-rho_max, rho_max]`. The kick fires iff `u_t < p` and moves the T-block **before**
  the inner step:
  `x <- x + s d_t (cos theta_t, sin theta_t)`, `phi <- phi + s rho_t`, where
  `s = max{1, 1/2, 1/4, 1/8 : pen(after) <= max(pen(before), 1 px)}`, else `s = 0`.
  `pen` = deepest overlap of the block with the agent or a wall (pymunk 7.3 reports penetration
  as a positive contact distance). Draws are independent of p, so fired(p=0.05) ⊆ fired(p=0.15)
  with identical `(theta, d, rho)`, and cross-p comparisons are paired (unit-tested).
  Provisional ranges (`config/cvar/env/pusht_stoch.yaml`): `d in [5, 20]` px, `rho_max = 10 deg`.
  They are picked by the spread study.
- **Measured side effect:** with p = 1 and near-block random actions (10 episodes x 200 steps),
  kicks applied at s = 1 / 1/2 / 1/4 / 1/8 / vetoed: 0.561 / 0.0835 / 0.0585 / 0.052 / 0.245.
  So in contact-heavy play the full-size kick rate is about 0.56 p. Logged per step in
  `info["cvl_kick"] = [fired, u, theta, d, rho, s]`. The spread study reports the applied rate
  for expert-like plans.
- **Choice: physics knobs** (per episode, drawn always, applied only if `randomize_physics`):
  - "friction" = **ground drag**, `dv/dt = -c v` through `space.damping = exp(-c)`. Velocity kept
    per substep is `exp(-c dt)`; upstream is `c = inf`. Provisional `c ~ U[10, 50]` 1/s
    (time constant 20-100 ms). It acts on the block only; the kinematic agent ignores damping.
  - "mass" = block mass `m ~ U[0.5, 2]` with the moment of inertia held at 3000. This changes the
    radius of gyration `k = sqrt(I/m)`, which is the only mass change that does anything here.
  - agent-block contact friction `mu` (block shapes `mu`, agent 1.0; pymunk multiplies them) is
    available but off (`[0, 0]`).
- Rejected: velocity impulses and forces during substeps (shown above); a pivot/gear
  ground-friction constraint. That would replace upstream's quasi-static contact model even at
  p = 0, so it can't be bit-for-bit.
- Effect on proposal: "impulse" now means a pose kick, and "friction/mass" are concrete pymunk
  parameters. The spirit (random external pushes + per-episode physics) is unchanged.

## 2026-11-12: Physics resampling is a separate flag, OFF for the main p-sweep

- Choice (Rohan): `randomize_physics` is independent of `p` and **off for the whole main sweep**
  `p in {0, 0.05, 0.15}`, so p is the only knob and p = 0 is exactly upstream.
- Why: impulses are i.i.d. per-step noise, which the flow head models (fresh eps every rollout
  step). Friction/mass is a per-episode hidden parameter whose errors are correlated across steps,
  which independent per-step sampling under-represents. Mixing them would confound the
  p = 0 -> 0.05 step.
- Secondary condition: `randomize_physics` ON at p = 0 (physics noise alone) and p = 0.15 (both),
  flow and deterministic heads only, CVaR vs mean cost. It's on the cut list right after TwoRoom.
- Effect on proposal: **deviation**. The proposal resampled friction and mass at every p.
  Spec sections 2, 7 and 9 updated.

## 2026-11-12: Eval start/goal states and normalization stats from a transient expert copy

- Context: `eval.py` needs `pusht_expert_train` for StandardScaler stats and start/goal states.
  The HF model repo has no stats. `~/private` is at its quota (~25 GB by `du`; unconfirmed).
- Choice: download `pusht_expert_train.h5.zst` (13,136,247,974 B; 46,300,921,856 B decompressed)
  into the worker's node-local `/tmp`, extract into `$STABLEWM_HOME/pusht/expert_eval_states.npz`
  (292,753 B), and delete the temp files (`scripts/fetch_expert_stats.sh`,
  `cvar/data/extract_eval_states.py`). The npz holds the scaler stats (n = 2,336,736 rows),
  upstream's exact 50 pairs (seed 42), 1,000 pairs for our evals (seed 0), and 8 init/goal frames.
- Verified: goal rows = init + 25 in the same episode (`step_idx`, `episode_idx` stored). The
  sampler matched `eval.py`'s literal loop on synthetic data. The scaler formula matched sklearn
  (max abs diff 0.0) on synthetic data. **Not** cross-checked by sklearn on the real columns
  (numpy-2 shadowing in that run).
- **2026-11-13 re-check on the real file** (second transient download, `fetch_expert_stats.sh --verify`
  -> `cvar/data/verify_eval_states.py`, which shares no code with the extractor and runs eval.py's
  code verbatim; `results/phase0/expert_eval_states_verify.json`): sklearn StandardScaler on the real
  columns matches the stored stats exactly (max abs diff 0.0 for mean, scale, var; n = 2,336,736);
  eval.py's literal per-episode length loop + sampling reproduces both sets' global rows, episodes
  and starts (50 at seed 42, 1,000 at seed 0); episode lengths match the stored `ep_len`; every
  stored init/goal column and the 8 frames equal the h5 rows. 20/20 checks pass. Each pair's global
  row index is stored (`<set>_row_init`, `<set>_row_goal`), so later checks don't need the dataset.
- Effect on proposal: none.

## 2026-11-11: Repo is a public fork of upstream LeWM

- Choice: the project repo is `TDKCoder/cvar-lewm` on GitHub (public), a fork of
  `lucas-maes/le-wm`. Remotes: `origin` = git@github.com:TDKCoder/cvar-lewm.git,
  `upstream` = https://github.com/lucas-maes/le-wm.git.
- Base: at setup, `main` == `upstream/main` == `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`.
  Our work is layered on top (agent kit, `cvar/` package) without editing upstream files.
- Public means anything committed is visible: no credentials, cluster usernames beyond what's
  already in the kit, or large data in git.
- Laptop checkout lives at `~/projects/ECE285/Project/cvar-lewm` (SETUP.md's commands updated
  2026-11-12; the scripts are path-independent).
- Effect on proposal: none.

## 2026-11-10: Claude Code runs on the laptop; commands run in a CPU worker pod

- Context: `curl https://api.anthropic.com` from a DSMLP pod returns 000 (blocked), so Claude
  Code can't run inside a pod.
- Choice: Claude runs in WSL2 on Rohan's laptop. The laptop repo is the source of truth;
  `scripts/sync.sh` mirrors it to the cluster and `scripts/remote.sh` runs commands in a free
  CPU-only worker pod via one shared SSH connection (ControlMaster). GPU jobs are still prepared by
  Claude and submitted by Rohan (`scripts/submit_job.sh`), now from the laptop, from a per-job code
  snapshot on the cluster.
- Rejected: tunnelling the pod's API traffic through the laptop (routes around a campus firewall).
- Verified with a probe pod: login `~` is the pod's `~/private`, so the mirror at login
  `~/cvar-lewm` is `~/private/cvar-lewm` in pods. kubectl needs a login shell over SSH; the scripts
  wrap remote commands in `bash -lc`.
- Effect on proposal: none.

## 2026-11-09: GPU jobs are submitted by hand

- Context: DSMLP charges Service Units for every GPU launch and the default budget is about 10 SU
  per week. CPU-only pods are free and not idle-culled.
- Choice: Claude only prepares GPU job scripts; Rohan submits them after seeing the SU estimate.
- Effect on proposal: none.

## 2026-11-09: Schedule re-based to start Nov 9

- The proposal's 8-week plan started Oct 26. Weeks are compressed to six (A-F) in
  `docs/project-spec.md`; cut order is listed there.
