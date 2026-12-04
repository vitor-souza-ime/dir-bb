# Real LiDAR geometry benchmark

## Data provenance

Source: StachnissLab, University of Bonn, [Pre-2014 Robotics 2D-Laser Datasets](https://www.ipb.uni-bonn.de/datasets/). Use the raw logs, not corrected logs.

| Dataset | Raw file | Original credit |
| --- | --- | --- |
| MIT CSAIL | `csail-oldcarmen.log.gz` | recorded by Cyrill Stachniss |
| Intel Research Lab | `intel.log.gz` | provided by Dirk Haehnel |
| Freiburg Building 079 | `fr079-complete.log.gz` | recorded by Cyrill Stachniss |

Official raw-log URLs:

- https://www2.informatik.uni-freiburg.de/~stachnis/datasets/datasets/csail/csail-oldcarmen.log.gz
- https://www2.informatik.uni-freiburg.de/~stachnis/datasets/datasets/intel-lab/intel.log.gz
- https://www2.informatik.uni-freiburg.de/~stachnis/datasets/datasets/fr079/fr079-complete.log.gz

### Alternative sources (preferred after the connection refusal)

| Dataset | Exact filename | Download / source | Published MD5 |
| --- | --- | --- | --- |
| MIT CSAIL | `mit-csail-3rd-floor-2005-12-17-run4.flaser.log.gz` | [MIT archive download](https://dspace.mit.edu/bitstreams/16bd6d2c-f8b9-419c-9274-2eb254b6ca1e/download), [record](https://dspace.mit.edu/entities/publication/830bf3be-38dc-4d18-be84-075fe383a683) | `5a119ad29f58fb338ee1e5c54edfbb5a` |
| Intel Research Lab | `intel.clf` | [GitHub raw mirror](https://raw.githubusercontent.com/xiaofeng419/SLAM-2D-LIDAR-SCAN/master/DataSet/RawData/intel.clf), [file record](https://github.com/xiaofeng419/SLAM-2D-LIDAR-SCAN/blob/master/DataSet/RawData/intel.clf) | Not available |
| Freiburg 079 | `fr079.log.gz` | [MIT archive download](https://dspace.mit.edu/bitstreams/00c362cb-47de-4d02-ae06-3814c038c1ea/download), [record](https://dspace.mit.edu/entities/publication/2fe88c52-8693-4343-add4-b09f07257f94) | `2a7c39b7eacaecd70cf400b9d8f2cb55` |
| Freiburg 079 (additional fallback) | `fr079.clf` | [GitHub raw mirror](https://raw.githubusercontent.com/xiaofeng419/SLAM-2D-LIDAR-SCAN/master/DataSet/RawData/fr079.clf) | Not available |

The MIT records document real laser and odometry logs and publish MD5 values for the compressed downloads. The third-party GitHub mirror lists CARMEN files under `RawData`; its byte identity with the original publisher's logs is unverified. Alternate records may have different scan counts or preprocessing; report the exact file and SHA-256 rather than claiming equivalence. Prefer the recorded MIT archives for CSAIL and Freiburg; Intel has the third-party mirror and original Freiburg URL as options. The alternate binary files could not be retrieved in the preparation environment; they are not claimed to have been parsed or independently verified.

Use `--download-only` first. If automatic download fails, download one listed file for each dataset in a browser, keeping its exact filename, and place it under `data/real/`. Uncompressed `.log` counterparts are accepted; published archive checksums apply only to the compressed file. `--offline` disables downloads. The downloader attempts all requested datasets, reports any unavailable data and does not start solver runs until all requested datasets and samples pass preflight. Each downloaded file is parsed to EOF before it is accepted; invalid HTML, truncated gzip and checksum mismatches are rejected. The program records actual source provider, URL, filename, SHA-256, file size and whether the archive MD5 was checked. Cached/manual files without a publisher checksum are not independently authenticated. No synthetic substitutions or silently omitted datasets.

## Prespecified experiment

- 12 equally spaced usable front-laser records per dataset, independent of solver results.
- 24, 32, 48 and 64 nominal angular bins; selection budgets of 6 and 8 blocks. Each block contains two valid real returns, and four angular sectors model structured loss. Record actual block count; no interpolation or synthetic replacement. Skip and log cases without enough valid blocks or all four failure groups. 3 × 12 × 4 × 2 = 288 attempted instances; 4 methods, one repeat, up to 1,152 runs. The actual number can be smaller due to predeclared exclusions.
- Methods: Robust Greedy, MILP-OA, MILP-OA-LP (strengthened), and proposed DIR-BB. All optimize identical matrices and the same robust directional objective. Deterministic pseudorandom method order per instance and repetition. Robust Greedy has no informative certificate. MILP-OA-LP shares the LP cut family with DIR-BB; neither MILP implementation is a published specialized reproduction.
- Nominal three-second budget per exact optimizer, including initialization. Cooperative termination may overrun. Record real elapsed time, memory/frontier termination and status. Do not drop timeouts. Numerical gap = (U-L)/U. Excess over the best observed feasible value is a separate quantity, not proof of distance to the optimum.
- FLASER uses the front 180-degree convention. ROBOTLASER1 uses header angles, resolution and maximum range. If both streams occur, choose the one with more valid records, breaking ties toward ROBOTLASER1. See [CARMEN](https://www.cs.cmu.edu/~carmen/other_programs.html) and [logger format](https://www.lcad.inf.ufes.br/wiki/index.php/Logger). Reject invalid ranges, values at/below 0.08 m or at/above the sensor limit capped at 30 m; local normals use adjacent rays with discontinuity rejection. Use first/last eligible return per bin and planar point-to-line Jacobians in sensor coordinates. The prior, nominal noise and task direction vectors are inherited from simulation, not empirically calibrated to each real scanner.
- Raw scans alone are used to derive the information matrices. There is no scan-to-scan registration, physical trajectory evaluation, true pose, ATE or RPE for the real data. Simulated dropout is not observed physical sensor failure. Frames in each log are correlated; report descriptive comparisons, not confidence intervals assuming independent robot trajectories.

## Outputs

`datasets.json` documents provenance; `instances.csv`, `skipped_cases.csv`, `scans/*.npz` and `matrices/*.npz` archive input geometry and the optimization problems. `runs.csv` records subsets, objective values, lower bounds, numerical certificates, gaps, runtime and termination reasons; `summary.csv` and `paired_summary.csv` report descriptive results. Figures are PNG (300 dpi) and SVG. `config.json` stores the protocol, environment and audited counts; `code_sha256.json` records source hashes. The validation ZIP includes results and the executed source files. The original complete logs remain in the ignored local cache, outside the ZIP. Derived data and figures still require redistribution review.

`--quick` runs 2 scans/dataset, 24/48/64 bins, k=6 and one second. `--download-only` checks data availability. `--frames`, `--sizes`, `--budgets`, `--seconds`, `--repeats`, `--datasets` and `--cache` customize the protocol. Record any changes before evaluation; do not tune the test to favor the proposed algorithm. The full default profile is recommended for the article.
