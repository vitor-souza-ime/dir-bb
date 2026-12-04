# DIR-BB

**A Joint Directional Bounding Algorithm for Certified Robust LiDAR Feature Selection in Mobile Robot Localization**

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Version](https://img.shields.io/badge/Scientific%20version-0-147d73)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Webots](https://img.shields.io/badge/Simulation-Webots-597a9b)
![Research](https://img.shields.io/badge/Research-Manuscript-lightgrey)

DIR-BB (Directional Branch-and-Bound) is a specialized combinatorial optimizer for selecting a fixed number of LiDAR observation blocks while minimizing worst-case directional pose variance under modeled single-sector measurement loss. It returns a feasible selection, a numerical lower bound and an optimality gap, including when interrupted by computational resource limits.

This repository accompanies the manuscript prepared for *Robotics and Autonomous Systems*. No publication, acceptance or DOI is claimed. The proposed scientific version is **0**; historical filenames are retained for reproducibility.

## Research contribution

DIR-BB exploits the structure of the robust inverse-information objective rather than relying exclusively on generic mixed-integer optimization. Its central contribution is the specialized integration of:

- Affine directional minorants for robust minimax observation selection.
- Reusable joint lower bounds computed from root LP dual weights.
- Cardinality-aware node evaluation through top-coefficient selection.
- Staged affine, union and local directional bounds within a prefix-batch branch-and-bound search.
- Numerical optimality certification under time and frontier limits.

### Mathematical model

For block $i$, let $A_i=H_i^\top W_iH_i\succeq0$ denote its information matrix, $g_i$ its sector label and $I_0\succ0$ the prior information. For failure scenario $f$,

$$
I_f(z)=I_0+\sum_{i:g_i\ne f}z_i A_i.
$$

With fixed task directions $j_t$, the objective is

$$
\min_{z\in\{0,1\}^n,\;\mathbf1^\top z=k}
F(z),\qquad F(z)=\max_{f,t}j_t^\top I_f(z)^{-1}j_t.
$$

The variational inequality

$$
j^\top M^{-1}j\ge 2j^\top v-v^\top Mv
$$

for positive definite $M$ yields affine supporting bounds $F(z)\ge c_\ell-d_\ell^\top z$. For nonnegative weights $w_\ell$ summing to one, define $\bar c=\sum_\ell w_\ell c_\ell$ and $\bar d=\sum_\ell w_\ell d_\ell$.

At a node with included blocks $P$, available blocks $R$ and residual cardinality $q=k-|P|$, the reusable joint lower bound is

$$
L_w(P,R)=\bar c-\sum_{i\in P}\bar d_i
-\operatorname{Top}_q(\bar d_R).
$$

Here $\operatorname{Top}_q$ sums the $q$ largest remaining coefficients. The finite-cut root epigraph LP supplies dual weights; their reuse permits inexpensive evaluation of valid lower bounds without solving a new LP at each node. Additional local bounds strengthen the enclosure. Given positive feasible upper bound $U$ and global lower bound $L$, the numerical gap is $100(U-L)/U$ percent.

The variational inequality, LP duality and branch-and-bound are established techniques. The manuscript develops the specialized integration, admissibility, relation to the finite-cut relaxation and certificate retention under interruption. It does not claim that dual aggregation itself is new.

## Algorithm overview

```mermaid
flowchart TD
    subgraph PRE["01 · Preparation"]
        A["Initialize feasible selection"] --> B["Root LP and affine supports<br/>Dual weights and reusable joint bounds"]
    end
    subgraph SEARCH["02 · Prefix-batch search"]
        B --> C["Priority frontier<br/>Minimum-bound batch"]
        C -->|"Continue"| D["Process prefix batch"]
        D -->|"Complete"| E["Evaluate leaves<br/>Update selection and U"]
        D -->|"Incomplete"| F["Staged node bounds<br/>Affine, union, directional"]
        F -->|"Prune"| G["Retain discarded bound"]
        F -->|"Expand"| H["Queue children with inherited bounds"]
        E --> C
        G --> C
        H --> C
    end
    C -->|"Frontier empty or resource limit"| I["Return selection, U, global L and status"]
    classDef math fill:#e6f3f0,stroke:#34867b,color:#174f49;
    classDef process fill:#e8eff8,stroke:#7895b3,color:#172f46;
    class B,F math;
    class A,C,D,E,G,H,I process;
```

See the [mathematical method](docs/MATHEMATICAL_METHOD.md) and [final protocol](docs/FINAL_PROTOCOL.md).

## Experimental design

| Source | Sampled geometries | Cases |
|---|---:|---:|
| Intel Research Lab | 12 scans | 96 |
| Freiburg Building 079 | 12 scans | 96 |
| ACES3 Austin | 12 scans | 96 |
| Webots corridor | 6 frames | 48 |
| Webots warehouse | 6 frames | 48 |
| Webots room | 6 frames | 48 |
| Independent synthetic geometries | 12 seeds | 96 |
| **Total** | **66** | **528** |

Each geometry is crossed with 24, 32, 48 and 64 nominal bins and selection budgets of six and eight blocks. Actual eligible block counts can be smaller. The study includes 2,640 primary runs, 504 ablation runs, 168 resource-sensitivity runs, 63 supplementary conic-comparison runs, 49 exhaustive consistency checks and 180 known-map localization episodes. No primary cases were excluded.

![Webots environments and recorded trajectories](docs/DIRBB_simulation_environments.png)

*Top-view reconstruction from original Webots geometry and recorded trajectories; not a simulator screenshot.*

## Experimental results

### Primary optimization comparison

All five methods are evaluated on the same 528 fixed cases. Certifying methods receive a nominal three-second wall-clock budget. DIR-BB uses a 200,000 pending-node frontier cap; the heuristics have no certification requirement.

| Method | Mean time (ms) | Mean gap (%) | Numerically certified |
|---|---:|---:|---:|
| Nominal Greedy | 33.29 | — | — |
| Robust Greedy | 46.48 | — | — |
| MILP-OA | 1,806.75 | 2.392 | 330/528 |
| MILP-OA-LP | 1,714.17 | 1.098 | 348/528 |
| DIR-BB | 927.51 | 1.972 | 395/528 |

DIR-BB certifies 74.81% of all cases. Ratios of mean elapsed times against MILP-OA and MILP-OA-LP are 1.95× and 1.85×. On jointly certified subsets, median paired speed ratios are 3.64× (322 cases) and 3.04× (329 cases), respectively. These conditional ratios must not be generalized to all instances. The strengthened MILP achieves the smallest pooled mean gap; DIR-BB is not universally superior.

### Real LiDAR results

| Recording | MILP-OA certified | MILP-OA-LP certified | DIR-BB certified |
|---|---:|---:|---:|
| Intel Research Lab | 62/96 | 68/96 | 73/96 |
| Freiburg 079 | 58/96 | 61/96 | 74/96 |
| ACES3 Austin | 65/96 | 68/96 | 80/96 |
| Total | 185/288 | 197/288 | 227/288 |

DIR-BB achieves more certifications and lower mean elapsed time in every recording than both tested MILP implementations. These are optimization experiments on real scan geometry, not physical-robot trajectory accuracy experiments.

### Independent conic comparison

The supplement uses an equivalent mixed-integer conic formulation implemented with PySCIPOpt/SCIP, on 21 prespecified instances (63 runs), with a nominal three-second budget.

| Method | Mean time (ms) | Mean gap (%) | Certified |
|---|---:|---:|---:|
| MISOCP-SCIP | 2,786.91 | 52.328 | 0/21 |
| MILP-OA-LP | 2,117.75 | 2.559 | 8/21 |
| DIR-BB | 1,197.82 | 3.868 | 13/21 |

The comparison supports specialization against the tested formulation and settings, not general dominance over SCIP or other tuned conic solvers.

### Controlled ablation

| Configuration | Mean gap (%) |
|---|---:|
| Full instrumented DIR-BB | 4.963 |
| No root LP | 17.172 |
| No local directional family | 6.285 |
| No local joint | 5.081 |
| No incumbent cuts | 5.051 |
| No union bound | 4.889 |

On 84 ablation instances, removing root LP aggregation substantially increases the mean gap. The full configuration reduces this gap by 71.10% relative to the no-root-LP configuration. Not all components improve every outcome: removing the union bound slightly improves the observed mean gap. These are controlled component removals, not comparisons against historical versions as independent algorithms.

### Resource sensitivity and downstream localization

Increasing the frontier cap from 50,000 to 500,000 reduces the mean gap from 6.774% to 4.372% on 14 difficult cases, with increased elapsed time. At ten seconds the strengthened MILP certifies 11/14 cases, compared with 7/14 for DIR-BB.

In known-map simulation, DIR-BB improves mean ATE relative to nominal exact selection (approximately 1.57 cm versus 2.15 cm), but full-scan ICP attains approximately 0.82 cm and is faster. Robust Greedy provides similar localization accuracy at lower cost. The intended application is budgeted selection with a numerical certificate, not a general replacement for ICP or SLAM.

## Reproduction

> **Required first step — download the real datasets.** The public source tree does not bundle the original third-party LiDAR logs or the private archive of extracted real scans. Obtain the three logs locally and verify them before running the paper benchmark. Use `--raw-all` consistently so the workflow processes raw logs rather than relying on private reference archives. The original study's exact filenames, source URLs and SHA-256 checksums are recorded in [dataset_provenance.csv](docs/dataset_provenance.csv).

### Windows / VS Code

Python 3.11 (64-bit) is recommended.

```powershell
git clone https://github.com/vitor-souza-ime/dir-bb.git
cd dir-bb
.\RUN_FINAL.cmd --download-only --raw-all
```

After preflight prints **ALL_REQUESTED_DATASETS_READY**, run:

```powershell
.\RUN_FINAL.cmd --offline --raw-all
```

No active Webots session, GPU or paid API is needed. The launcher installs pinned dependencies as needed. Completed paired cases are checkpointed; repeat the identical command to resume after interruption. Do not launch competing runs into the same output directory. Use --out PATH for a separate protocol; --quick is diagnostic, not paper evidence.

Successful completion prints FINAL_BENCHMARK_OK and creates a fresh validation_dirbb_final_*.zip. The published workflow acquires all three raw logs. The original study reused previously archived Intel and Freiburg samples and processed ACES3 directly. To reproduce the same inputs, use the exact source files and verify their SHA-256 values against the provenance manifest before running. The code supports alternative download sources, but a different checksum means a different input file and may change the experimental cases. The original reference archives are retained locally by the author, not required for a fresh raw-log run. To choose a different local cache, use `--cache PATH` in both commands.

### Independent conic supplement

After the main benchmark:

```powershell
.\INSTALL_CONIC.cmd
.\RUN_CONIC.cmd
```

The supplement uses selected fixed matrices from the completed main study and generates validation_dirbb_conic_*.zip without repeating the full primary study. The reported supplement used PySCIPOpt 6.3.0. Alternatively use RUN_FINAL.cmd --offline --raw-all --conic after installing SCIP.

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python final_benchmark.py --download-only --raw-all
python final_benchmark.py --offline --raw-all
```

The final experiments were conducted on a 64-bit Windows 10 desktop with an Intel Core i5-3570 processor (3.40 GHz), 16 GB of DDR3 RAM and integrated Intel HD Graphics. Optimization was CPU-based, without GPU acceleration. The software environment comprised 64-bit Python 3.11.0, NumPy 2.3.5, SciPy 1.17.0 and PySCIPOpt 6.3.0 for the conic supplement. Common BLAS thread settings were set to one. The hardware specifications were subsequently supplied by the author and are reported in Section 5.5 of the manuscript. Cross-platform commands are provided for reproduction, not a claim of identical timing.

## Dataset provenance

| Real CARMEN FLASER log | Credited collector | Usable front scans |
|---|---|---:|
| Intel Research Lab | Dirk Hähnel | 13,631 |
| Freiburg 079 | Cyrill Stachniss | 4,934 |
| ACES3 Austin | Patrick Beeson | 7,374 |

See the [StachnissLab dataset catalogue](https://www.ipb.uni-bonn.de/datasets/) and [real-data protocol](docs/REAL_DATA_PROTOCOL.md). The reported experiment used third-party mirrors; source URLs, SHA-256 values, scan indices and the ACES3 Git blob identifier are in the provenance manifest. The third-party LiDAR logs remain subject to the rights and applicable terms of their original rights holders. The repository provides acquisition and processing scripts, source URLs and recorded SHA-256 checksums to support reproducibility. These checksums establish the identity of the files used, not publisher-signed provenance or redistribution permission. Any software license granted for DIR-BB does not extend to third-party logs or other third-party material.

The acquisition module tries alternative sources. For exact reproduction of the paper, prefer these three files (subject to the original data terms) and compare the SHA-256 of each downloaded file with the [provenance manifest](docs/dataset_provenance.csv). If the automatic downloader selects a different file, obtain the intended file manually, place it in `data/real/` and move other cached variants outside that folder before preflight:

- [intel.clf (Intel Research Lab)](https://raw.githubusercontent.com/xiaofeng419/SLAM-2D-LIDAR-SCAN/master/DataSet/RawData/intel.clf)
- [fr079.clf (Freiburg 079)](https://raw.githubusercontent.com/xiaofeng419/SLAM-2D-LIDAR-SCAN/master/DataSet/RawData/fr079.clf)
- [aces.clf.txt (ACES3 Austin)](https://raw.githubusercontent.com/atiwari1704/AGV-TASK/main/TASK_5/aces.clf.txt)

On Windows, run `Get-FileHash data/real/intel.clf,data/real/fr079.clf,data/real/aces.clf.txt -Algorithm SHA256` to verify the cached files. The three hashes must match the provenance manifest for an exact-input reproduction. The acquisition code additionally provides alternate URLs, including these ACES3 sources:

- [aces.clf.txt (GitHub mirror)](https://raw.githubusercontent.com/atiwari1704/AGV-TASK/main/TASK_5/aces.clf.txt)
- [aces.clf (Bonn SPM-ICP)](https://www.ais.uni-bonn.de/~holz/spmicp/files/aces.clf)
- [aces_publicb.log.gz (Freiburg)](https://www2.informatik.uni-freiburg.de/~stachnis/datasets/datasets/aces/aces_publicb.log.gz)

The paper profile rejects logs with fewer than 1,000 usable scans. Missing real data are never replaced with synthetic observations.

## Experimental artifacts

- [Benchmark numerical summary](docs/benchmark_summary.csv) — primary, dataset-level, ablation, sensitivity and conic results, recalculated from the completed run-level archives (rounded to nine significant digits).
- [Localization numerical summary](docs/localization_summary.csv) — simulated trajectory metrics.
- [Dataset provenance](docs/dataset_provenance.csv) — exact source filenames, URLs, SHA-256 values and scan counts.
- [Independent conic comparison results](validation_dirbb_conic_20261203_175054_942077.zip) — numerical outputs and derived information matrices, not raw scans.

The original full benchmark archive and private real-scan reference archive are retained locally by the author because they contain copies of third-party measurements. They are not distributed in the current source tree. The public summaries and the downloadable-source workflow support inspection and independent reproduction; a new successful run regenerates the complete local archive, including CSVs, plots, selected scans and matrices. Do not commit locally acquired data or full run archives. The manuscript figures and tables derive from the completed original runs.

### Repository map

| Path | Purpose |
|---|---|
| [search_v4.py](search_v4.py) | Frozen DIR-BB solver (scientific version 0) |
| [ablation.py](ablation.py) | Controlled component ablations |
| [outer_approx.py](outer_approx.py), [strengthened_oa.py](strengthened_oa.py) | MILP baselines |
| [independent_conic.py](independent_conic.py) | Independent conic formulation |
| [final_benchmark.py](final_benchmark.py) | Main paper benchmark |
| [conic_supplement.py](conic_supplement.py) | Independent solver comparison |
| [real_data.py](real_data.py) | Dataset acquisition and validation |
| [final_report.py](final_report.py), [audit_results.py](audit_results.py) | Reports and consistency checks |
| [tests/](tests/) | Automated tests |
| [worlds/](worlds/), [controllers/](controllers/) | Webots environments |
| [docs/](docs/) | Mathematical and experimental documentation |

Run RUN_TESTS.cmd on Windows or python -m unittest discover -s tests -v in an activated environment. See [delivery validation](docs/FINAL_VALIDATION.md) for the scope of earlier diagnostics. The final study reports 49 exhaustive checks and objective/bound consistency checks; these are not interval-arithmetic verification.

## Limitations

- Numerical certificates depend on the fixed linearized model and floating-point tolerances.
- Time and frontier caps are distinct; early resource termination is not certification.
- Memory policies differ across solvers; matched resident-memory limits were not established.
- Real scans are drawn from three correlated indoor recordings, and simulated frames from three recorded base trajectories.
- Sector loss models grouped observation unavailability, not arbitrary physical sensor failure.
- The conic comparison contains only 21 cases. No universal solver dominance or physical-robot accuracy improvement is claimed.

## Citation and licensing

If using this research software, refer to the [project repository](https://github.com/vitor-souza-ime/dir-bb) and the manuscript title above. [CITATION.cff](CITATION.cff) contains provisional citation metadata; final author metadata and any DOI should be confirmed before claiming a formal citation.

The original DIR-BB source code and its associated original software documentation are released under the [MIT License](LICENSE), copyright (c) 2026 Vitor Amadeu Souza. This grant does not extend to third-party datasets, third-party software or materials, or copies of third-party observations contained in reference or result archives. Such material remains subject to its original rights holders' applicable terms. Public availability and recorded checksums do not establish permission to redistribute it. Consult the dataset provenance and original sources before reuse or redistribution.
