# Final experimental protocol — DIR-BB, scientific version 0

## 1. Fixed solver and data

The three frozen solver files are SHA-256 checked against the previously tested version. The final driver does not modify their mathematical operations. `ablation.py` is a separate instrumented copy; the full primary comparison calls the frozen solver directly.

| Source | Planned independent recording units or seeds | Samples | Nominal bins | Selection cardinalities | Planned cases |
|---|---:|---:|---|---|---:|
| Real Intel Research Lab | 1 log | 12 scans | 24, 32, 48, 64 | 6, 8 | 96 |
| Real Freiburg Building 079 | 1 log | 12 scans | same | same | 96 |
| Real ACES3 Austin | 1 log | 12 scans | same | same | 96 |
| Webots corridor, warehouse, room | 3 recorded trajectories | 6 frames per scene | same | same | 144 |
| Synthetic geometry | 12 independent seeds | 12 geometries | same | same | 96 |
| Total | | | | | 528 |

Counts are planned, before eligibility checks. Real logs are sampled at equally spaced interior record indices. In the original completed experiment, the previously selected 12 scans per Intel/Freiburg dataset were reconstructed from the prior user result archive and all 192 prior real matrix files and hashes were checked. That private archive contains third-party observations and is no longer distributed in the current public source tree. For public reproduction, obtain all three raw logs first and run the documented preflight and offline benchmark with `--raw-all`; verify the original filenames and SHA-256 values against [dataset_provenance.csv](dataset_provenance.csv). New samples are read directly from CARMEN FLASER/ROBOTLASER1 logs; the acquisition metadata includes source URL, source provider, recorder credit, raw hash and counts. Archived-scan use is explicitly distinguished from raw-log processing. FLASER angular interpretation uses the existing fixed front-scan convention of the prior benchmark; the range cap is 30 m. Local tangent estimation rejects invalid adjacent beams and geometric discontinuities. Two eligible points per block are retained. Blocks are assigned to four contiguous angular failure sectors. Actual eligible blocks can be fewer than nominal bins; exclude and record cases with fewer than k blocks or missing sectors, without replacing scans based on solver performance.

ACES3: Patrick Beeson, UT Austin, third floor of the ACES building. Catalog: https://dspace.mit.edu/entities/publication/c04c8fd5-aaae-4d13-80be-12fefdcc2045 ; CARMEN raw log catalog: https://www.ipb.uni-bonn.de/datasets/index.html ; Bonn original logfile listing: https://www.ais.uni-bonn.de/~holz/spmicp/ . The public mirror `atiwari1704/AGV-TASK`, `TASK_5/aces.clf.txt`, is checked against Git blob SHA-1 `927abe930a19e2b08469e28259f0bf861d0fd8c0`. This is not a publisher-provided checksum. Intel and Freiburg credits: Dirk Haehnel and Cyrill Stachniss, respectively. MIT CSAIL is not part of the final default protocol. Review data rights and cite original contributors.

## 2. Primary comparisons

Five methods share exactly the same matrices, cardinality, robust objective and deterministic shuffled order per case. They are DIR-BB, Robust Greedy (robust backward deletion and exchange), Nominal Greedy (same style of selection optimizing no-loss objective, then evaluated under robust loss), MILP-OA (HiGHS supporting-hyperplane outer approximation), and MILP-OA-LP (HiGHS strengthened LP-warmed outer approximation). The nominal and robust heuristics have no optimality certificate. The MILPs are independently controlled implementations, not official published-method reproductions. Exact methods use a nominal 3 s wall-clock budget including startup, with observed time and overrun recorded. DIR-BB uses a 200,000-node frontier cap; different memory policies prevent claiming identical RAM constraints. One timed run per case/method in the final study; prior timing runs are not pooled. Up to 2,640 primary runs. Thread environment is set to one for common BLAS libraries. Record actual platform and library versions.

## 3. Controlled ablation

Prespecified equally spaced eligible cases, up to three per source/dataset/size/cardinality at 48 and 64 nominal bins, k=6 and 8. Up to 84 cases and 504 runs across six conditions: full instrumented solver; without root LP-derived cuts; without local joint cuts; without local directional family (individual and its dependent joint cuts); without union bound; without incumbent-derived cuts (root LP cuts retained). All other search settings are unchanged. Full instrumentation is cross-checked against the frozen solver on small exhaustive problems. Pruning counts are sequential first-applicable stage counts and depend on order; they are not causal attribution. Time-sensitive paths may differ because of instrumentation overhead. The full method in the primary results is never the instrumented copy.

## 4. Resource sensitivity and exact checks

One equally prespecified eligible case per source/dataset/size at 48 and 64 bins, k=8. Compare DIR-BB frontier caps 50k/200k/500k at the nominal primary budget; compare DIR-BB, MILP-OA and MILP-OA-LP at 1/3/10 s with default cap. Up to 168 runs. Seven small matrix restrictions (first 12 eligible blocks from a prespecified 24-bin case, k=4) are exhaustively enumerated and compared against DIR-BB and all six ablations. Enumeration is an independent exact reference on the restricted problems, not a scalability claim. Automated tests include independent exhaustive comparisons and interruption bounds.

## 5. Independent conic formulation (optional backend)

For each failure f and direction j, write I=B0 B0^T and Ai=Bi Bi^T with PSD factors. Given binary z, the variational identity is

`j^T M_f(z)^(-1) j = min sum_i ||u_i||^2 / z_i + ||u_0||^2`

subject to `B0 u0 + sum_{i:g_i != f} Bi ui = j`, with the closed perspective convention forcing `ui=0` when `zi=0`. This follows by minimizing a positive quadratic norm with a linear equality; the witness for active factors is `ui=Bi^T M_f(z)^(-1) j`. Introduce nonnegative `ti` and impose `||ui||^2 <= zi ti`, `||u0||^2 <= t0`, `sum ti <= eta` for each f,j, then minimize eta with the same binary cardinality. This is a mixed-integer rotated-cone formulation, implemented through SCIP's global nonlinear constraints; no DIR-BB supporting cuts are used. Positive eigenvalues are retained, and numerical negative roundoff is truncated. The witness is validated against inverse matrix objectives; the backend itself requires installation and a small exhaustive test on the researcher's computer. It is optional, and no result is manufactured when absent. The supplement selects one case per source/dataset/size at 24,48,64, k=6 (up to 21 cases, 63 paired runs). It reports SCIP's actual feasible solution, verified by the common objective evaluator, and numerical lower bound with conservative padding. Time includes model construction. Do not claim a published algorithm reproduction or backend superiority without results.

## 6. Robotics and failure scenarios

Every primary selection is evaluated in no-loss and each modeled single-sector loss scenario. These are predicted directional variances, not observed localization errors. The secondary localization study uses three original Webots trajectories, three noise seeds, four conditions (clean, sector loss, burst loss, outliers) and five methods (DIR-BB, Robust Greedy, nominal exact selection, full-scan ICP, odometry), 180 episodes. All methods share noise and loss realizations within a trial; loss is applied after selection and is not revealed to the selector. Known-map point-to-line registration uses simulated odometry and noisy scans, with ground truth used for evaluation. Report ATE/RPE, task error, retained points and time; no actual physical robot ground-truth performance is implied. Nominal exact selection in the small-block localization test differs from Nominal Greedy in the larger optimization benchmark.

## 7. Auditing and tables/figures

Every selected subset is checked for cardinality, valid indices and objective value; each matrix has a hash. Per-case bounds are checked against all observed feasible values, including a cross-study audit. Exact certificates use the frozen tolerance of 1e-7 (numerical, not formal interval proofs). Status, lower/upper bounds, nominal/actual size, wall time, overruns, frontier caps, nodes and pruning counts are archived. Use within-dataset descriptive paired comparisons, because scans from one recording are correlated; synthetic confidence intervals bootstrap independent seeds at fixed size and k only. Ratios on jointly certified cases are explicitly conditional, not a substitute for all-case certificate rates and gaps. No significance claim on independent real trajectories from three correlated recordings.

- `primary_runs.csv`, `ablation_runs.csv`, `sensitivity_runs.csv`: raw run-level tables.
- `instances.csv`, `matrices/`, `scans/`, `dataset_provenance.json`, `skipped_cases.json`: reproducibility inputs and provenance.
- `table_primary_detail.csv`, `table_primary_by_size.csv`, `table_primary_by_dataset.csv`, `table_paired.csv`, `table_synthetic_bootstrap.csv`, `table_ablation.csv`, `table_sensitivity.csv`: graph/table-ready data.
- `failure_scenarios.csv`, `table_failure_scenarios.csv`, `localization_episodes.csv`, `localization_steps.csv`, `localization_summary.csv`: robotics and dropout analyses.
- `exact_small_checks.csv`, `cross_study_audit.csv`: verification.
- `figures/`: scaling, ablation, sensitivity, real scans, sector loss, trajectory and localization figures as PNG 300 dpi and SVG.
- `protocol.json`, `completion.json`, `checkpoints/`, `code/`: run environment, completion status and recoverable execution record.

The manuscript should use each table/figure for a distinct purpose; do not repeat identical numerical information. Retain all failures and unfavorable comparisons. The new protocol does not itself establish novelty or guarantee journal acceptance.
