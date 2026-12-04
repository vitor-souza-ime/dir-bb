# Delivery validation — final paper benchmark

The frozen DIR-BB solver files match their original SHA-256 hashes. This delivery was tested in a Linux container with Python 3.13; the Windows launcher is supplied but was not executed here. The researcher's previous Windows run validated the pinned dependencies and 25 earlier tests. No full paper-profile run or external SCIP result is claimed for this delivery.

## Checks performed

- Automated suite: 33 tests collected, 32 passed, one skipped because the optional PySCIPOpt backend is unavailable. Tests include exact enumeration, ablation/full-solver equivalence on small instances, interruption bounds, CARMEN parsing, local HTTP fallback and archive reconstruction.
- Reconstructed and verified 192 real-data matrices from the previously uploaded result archive, representing 24 selected scans from Intel Research Lab and Freiburg 079.
- Reconstructed 240 Webots/synthetic matrices and compared every matrix, direction, prior and group assignment with the prior simulation result archive. Full-size preparation with the two archived datasets yielded 432 cases.
- Verified the public ACES3 mirror file through GitHub's repository interface: CARMEN FLASER records with 180 beams and Git blob SHA-1 `927abe930a19e2b08469e28259f0bf861d0fd8c0`. Three retrieved scan records were locally parsed, and eligibility was checked at 24/32/48/64 nominal bins. The full raw download remains unverified because this container cannot resolve external download hosts.
- Ran the complete quick diagnostic twice, including the final cross-study audit. The second diagnostic used the prior Intel/Freiburg scans, a three-record excerpt of actual ACES3 scans, Webots and independent synthetic inputs: 14 prepared cases, 70 primary runs, 42 ablation runs, 63 sensitivity runs, 49 small exhaustive checks, 350 failure-scenario rows and five localization episodes with 55 step records. Every full-size case was cross-audited. The diagnostic generated its result ZIP and PNG/SVG figures. These are diagnostic results only, not paper-profile evidence.
- Verified that full-profile data preflight rejects a three-record ACES3 excerpt and does not start solver runs. The quick profile accepted that diagnostic excerpt. The excerpt is not included in the delivery.
- Checkpoint reuse and changed-protocol rejection are covered by tests. Output is archived only after completion. The full paper profile must be run on the researcher's computer.
- Validated the independent rotated-cone mathematical witness against direct inverse objectives. The optional SCIP backend and supplement could not be executed; their actual numerical behavior remains to be tested after installation. The supplemental launcher is separate to prevent repetition of the main experiment.

## Evidence and limitations

`FINAL_TESTS.txt` records the local test suite. `FINAL_QUICK_COMPLETION.json` records the quick diagnostic counts and explicit diagnostic status. No fabricated dataset or synthetic stand-in is used for full-profile real experiments. No original-publisher checksum or permission is asserted for a third-party mirror. The prior result archives are included under ignored `private_reference/` for local reproducibility; review rights before redistribution. The code and documentation are in English, with historical implementation filenames preserved to maintain the frozen core.
