# B6/R6 peak extension (2026-11-25)

Same six tau (.4,.5,.6,.9,1,1.1), bias-free KQV and Gamma ridge only.
Each model reuses 150 certified B5/R5 endpoints and adds 66 (11 per tau).
The five existing pools each gain dataset r5; pool b5 gains six datasets.
All scientific settings, convergence thresholds, seed conventions and evaluation M
are unchanged. Copies are verified by SHA256 and retain source provenance.
B4 and B5 results are preserved. Affine recovery is untouched.

The queue waits until the B5 parent is complete, then prepares and launches B6 on
CPU6/7 with BLAS1, below-normal priority. A failed/paused/time-limited parent blocks
the queue for diagnosis rather than restarting or reclassifying its models.
Original parent absolute deadline and per-model 7200 active-second cap are retained.
Run: `.venv/Scripts/python.exe -B -u scripts/run_peak_extension_b6.py queue`
Report: `.venv/Scripts/python.exe -B scripts/report_study.py --config configs/ell9810_peak_b6r6.json`
Complete certified 6x6 ensembles only; raw decomposition and R-corrected E1 distinct.
Use paired pool bootstrap differences; B6 confidence intervals remain exploratory.
More realizations do not guarantee a smaller realized interval or distinguish peaks.
