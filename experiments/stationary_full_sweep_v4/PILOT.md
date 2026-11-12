# Phase 1: completed pilot and execution decision

All three new seed302 pilots passed the unchanged stationarity acceptance criteria; three seed301 endpoints were audited without retraining. Same-dataset seed comparisons are in pilot_summary.json. Maximum IDG prediction RMS difference was 2.25e-6; maximum ICL difference was 1.06e-5. These limited checks do not prove a unique global optimum.

Tau .5:102.8 s; tau .7:276.4 s including independent perturbation checks; tau1:694.3 s including saved345-step continuation and16 conditional Newton corrections. Peak process RSS was757 MiB. New pool generation cost8 s for n900 and78 s for both4096-context evaluation sets.

The tau1 SVD trajectory was deliberately continued from its saved345-step factors using the already validated Newton route. New high-tau jobs use325 SVD steps before fallback. Lower-tau jobs allow up to1000 SVD steps. The objective and all acceptance thresholds remain fixed; no curve or peak was used to select them.

|B|R|models|point estimate h|with50% margin h|
|---|---|---|---|---|
|2|4|56|5.2|7.8|
|4|4|112|11.3|17.0|
|8|4|224|23.5|35.3|
|8|8|448|47.7|71.6|

These are extrapolations from three pilots, not guarantees. All-model worst-case cost is86.4h, exceeding the remaining compute window. Start B2/R4; before each next block use observed90th-percentile job cost times1.5 and stop expansion if it does not fit. Compute cutoff SundayNovember15 14:00KST; outputs by18:00. A model failure halts the queue for review rather than silently excluding a hard case. Phase3 extra tau and Phase4 architecture expansion are deferred until the primary sweep is assessed.

Checkpoint continuation and duplicate-worker rejection were tested. The detached process remained active after the launching shell exited. Existing softmax was neither stopped nor reconfigured. Affinity4,5 is not exclusive CPU ownership; softmax can use all8 CPUs. The .5/.7 pilots were at normal priority, and tau1 continuation/main are below normal.

Large data/checkpoints remain in local runs, excluded from Git. The publication includes only source, configuration, reviewed lightweight audit/results and figures.
