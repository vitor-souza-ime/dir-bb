# DIR-BB

Directional Branch-and-Bound for certified robust LiDAR feature selection in mobile robot localization. Scientific version **0**. Research software; no published paper or DOI is claimed.

DIR-BB minimizes the worst directional variance of a fixed linearized planar localization problem under modeled single-sector observation loss and a cardinality budget. The frozen solver combines directional bounds, LP-dual joint affine minorants and bounded best-first branch-and-bound. It returns a feasible upper bound, numerical lower bound and residual gap, including interrupted runs. It is not a replacement for ICP or full SLAM.

## Final paper benchmark — Windows / VS Code

Extract the full archive, open `dir-bb` in VS Code, and use its PowerShell terminal. Python 3.11 (64-bit) is recommended. No Webots session, GPU or paid API is required.

```powershell
.\RUN_FINAL.cmd --download-only
```

This checks the two previously audited real-scan archives and obtains ACES3 Austin. The program validates the logs, samples and eligibility before starting any solver. Continue only after `ALL_REQUESTED_DATASETS_READY`:

```powershell
.\RUN_FINAL.cmd --offline
```

The default paper profile reruns all primary comparisons on identical matrices, then the ablations, time/frontier sensitivity, exhaustive checks, modeled dropout and known-map localization. The program saves a checkpoint after each complete paired case. If interrupted, repeat the same command; completed checkpoints are audited and reused. Do not run multiple copies into the same output directory. Successful completion prints `FINAL_BENCHMARK_OK` and creates `validation_dirbb_final_*.zip` in the repository root. It contains matrices, individual results, summaries, plots (PNG 300 dpi and SVG), localization logs and metadata. Keep this archive for the paper. The `--quick` profile is a diagnostic only, not paper evidence. `--out PATH` starts a separate study if changing the protocol.

The earlier real-data and simulation result archives are included privately, so Intel Research Lab and Freiburg 079 can be rerun using exactly their already extracted scans. The pipeline independently reconstructs and checks all archived matrices. It does not claim to have re-downloaded the original files. To reprocess raw logs instead, use `--raw-all --cache PATH` in both commands. Without private archives, the downloader obtains the required raw files. The default three dataset names are `intel_lab`, `freiburg_079`, `aces3_austin`.

### ACES3 download fallback

The first source is the public GitHub mirror (CARMEN FLASER data), whose Git blob SHA-1 is checked. If it fails, the pipeline tries the Bonn SPM-ICP original log and Freiburg raw log. If all sources fail, manually save one of the following files in `data/real/` and repeat preflight:

- `aces.clf.txt`: https://raw.githubusercontent.com/atiwari1704/AGV-TASK/main/TASK_5/aces.clf.txt
- `aces.clf`: https://www.ais.uni-bonn.de/~holz/spmicp/files/aces.clf
- `aces_publicb.log.gz`: https://www2.informatik.uni-freiburg.de/~stachnis/datasets/datasets/aces/aces_publicb.log.gz

The paper profile rejects source logs with fewer than 1,000 usable scans, to prevent short diagnostic excerpts from becoming paper data. A valid file can still have ineligible angular partitions; every excluded problem is recorded. No synthetic replacement of missing real datasets is allowed. A mirror checksum establishes file identity, not original publisher provenance or a redistribution license.

### Optional independent conic solver

The independent formulation requires PySCIPOpt/SCIP (not installed in the delivery test environment). After the main benchmark completes, optionally run:

```powershell
.\INSTALL_CONIC.cmd
.\RUN_CONIC.cmd
```

The second command uses the selected matrices of the completed main study and runs only the independent comparison, with fresh paired DIR-BB and MILP-OA-LP runs. It creates `validation_dirbb_conic_*.zip`; it does not repeat the entire primary study. The alternative `RUN_FINAL.cmd --offline --conic` includes this comparison in the main run, but use it only after SCIP installation and the optional small exact check pass. SCIP's numerical certificates are not interval-verified; the formulation is independent but not a reproduction of a named published solver paper.

## Protocol and outputs

See [Final protocol](docs/FINAL_PROTOCOL.md) for sampling, baselines, ablations, resource caps, statistical treatment and limitations; [Mathematical method](docs/MATHEMATICAL_METHOD.md) for the frozen mathematical model; and [Delivery validation](docs/FINAL_VALIDATION.md) for exactly what was tested locally.

![Recorded Webots environments and trajectories](docs/DIRBB_simulation_environments.png)

This is a top-down reconstruction from simulation geometry and recorded trajectories, not a Webots screenshot. All older mode names are internal implementation history; only DIR-BB version 0 is proposed in the paper. Older comparison scripts remain available for historical reproducibility, but their results must not be presented as independent published baselines.

## Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python final_benchmark.py --download-only
python final_benchmark.py --offline
```

The new launcher avoids reinstalling pinned dependencies when they already match. `RUN_TESTS.cmd` runs all automated tests separately. The GitHub Actions workflow checks Windows and Ubuntu, with Python 3.11/3.13. It has not been run on GitHub in this delivery.

## Public release

Do not upload `private_reference/`, `data/real/`, local results, or result ZIPs before verifying the data rights. Those paths are ignored by Git. The private reference archives contain researcher-generated results derived from third-party logs and are for local reproducibility. The repository itself does not include complete raw third-party logs. Confirm simulation data publication permission as well. `CITATION.cff` is provisional; insert the actual author name and ORCID. The rights holder must choose and add a software license. No affiliation, author consent, publication status or DOI is invented.

## Limitations

Real-scan optimization evaluates local linearized information, not a physical-robot trajectory. No real ATE/RPE is claimed. Webots localization is known-map replay with modeled post-selection observation loss. Real scans within a log are correlated, and the three simulated scenes are three recorded base trajectories. Numeric gap certificates depend on floating-point calculations. Budgets are nominal, and memory policies differ. The proposed method may not outperform all comparators; report unfavorable and unresolved cases as well. No claim of mathematical novelty over the entire literature or guaranteed Q1 acceptance is made.
