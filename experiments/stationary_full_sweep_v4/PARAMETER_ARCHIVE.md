# Parameter preservation for later architecture comparisons

No new training or change to the objective/acceptance thresholds is made.
Run `.venv/Scripts/python.exe -B experiments/stationary_full_sweep_v4/scripts/archive_parameters.py` to refresh. The regular report also calls this exporter.

Output: `runs/stationary_full_sweep_v4/parameter_archive/<job>/<checkpoint SHA256>/`.
Existing checkpoint versions are retained. The index lists currently accepted endpoints; prior hash directories remain available.

## Saved data
- Lossless original checkpoint and named Q/K/V matrices, readout and biases, without balancing or rescaling.
- Augmented matrix rows 0:30 = input x, row 30 = label y, row 31 = affine constant. Columns = 30 hidden channels. Kernel has 31 rows; final augmented row is the projection bias.
- QK^T, V r and their outer-product coefficient tensor, plus attention scale C=(ell+1)/sqrt(d). Prediction is C sum_ijk q_i T_ij G_jk w_k + b. G symmetry and zero query-label create redundancies; tensor entries are not all independently observable.
- H_only_active_mask reproduces architecture.py mask_for('both'): V input-x rows, Q/K/V biases and output bias are zero. It identifies the implemented H-only constraint, not an assertion that each raw coordinate has a unique counterpart in Gamma theory. Query label row is observationally inactive because its input is zero.
- Matched direct-ridge Gamma, predictions, data hashes/source paths, acceptance/convergence metadata and configuration when available. Original data files and initialization caches remain in their existing locations; source paths/hashes preserve linkage.

Do not compare signed parameter means as a definitive measure. Factor rescaling/rotations can change raw magnitudes without changing the prediction. Raw factors, composite coefficients and retained contexts permit later norm and prediction-contribution/covariance analyses. No preferred statistic or equivalence between factor L2 and Gamma ridge is imposed here.

All accepted jobs are exported, including pilot jobs outside the 56-model stage. Export count is not stage completion count. In-progress/failed checkpoints remain untouched at their original locations and are not labeled accepted by this exporter.

Verification: exact reconstruction of the saved flat vector from named matrices and equality with the original checkpoint. This validates lossless storage; it is not a new optimizer or forward-model validation.
