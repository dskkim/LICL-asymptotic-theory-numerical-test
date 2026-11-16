# Trust-region continuation of the matched theory-block pilot

Start from the saved pilot checkpoint, SHA256 d1142f56a27f7c753eb9021c1048cb11e110a3fb5797c3354bd1b46faf806cb9. Original pilot files remain unchanged. Results are separate under runs/theory_full_kqv_control_v1/trust_v1.

Full Q,K factors remain optimization variables. V's last row is conditionally minimized; other unobservable entries retain their exact factor-L2 zero optimum. For F(x)v predictions, A=F^T F+n*lambda/2 I, the exact directional derivative satisfies A*dv = -dF^T(Fv-y)-F^T*dF*v. Differentiate the complete factor gradient using this dv to obtain the conditional Hessian-vector product, including residual curvature. No finite-difference approximation is used inside trust-krylov.

Three directional central-difference tests at the saved endpoint and Hessian symmetry validate the implementation before optimization. Objective and gradient are both divided by lambda for solver scaling, without altering the optimum. Same lambda1e-6, data and evaluation hashes, full precision and fixed-last-coordinate architecture.

CPU affinity6,7, one BLAS thread, below-normal priority. Existing32-model driver uses4,5 and is neither stopped nor modified. Physical cores/cache are shared hardware, so zero runtime interference cannot be guaranteed, but thread count and affinity limit contention.

Baseline <=180seconds/1500iterations. If relativegradient<1e-3, two seeded relative1e-3 perturbations are optimized by the same trust method for <=90seconds each. Both must meet relativegradient<1e-3, objective difference<1e-7, and each ICL/IDG prediction RMS<1e-3. Strict1e-5 verdict also saved. Solver success alone is never the acceptance test. Time checks occur at callbacks; an in-flight Krylov step may finish after the nominal limit. No ensemble expansion.

Run: `.venv/Scripts/python.exe -B -u experiments/theory_full_kqv_control/trust.py`.

Outcome: baseline163 iterations/181.7sec, relativegradient0.0088194 >0.001. NOT certified; perturbation verification not run. Original pilot checkpoint hash unchanged. Provisional MSE train2.6756e-7, IDG0.521585, ICL7.527072. Same dataset comparison exported to results/tables/theory_full_kqv_trust_v1. No ensemble expansion. Next diagnostic: curvature conditioning and factor-gauge redundancy, without loosening acceptance.
