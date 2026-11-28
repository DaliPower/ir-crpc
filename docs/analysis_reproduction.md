# Supplementary analysis reproduction

The supplementary material preserves the completed weak-bus, converter-dynamics, and continuation-power-flow analyses. The public scripts retain their original research-directory paths. The repository update supplies their local Python dependencies and documents the archived evidence; it does not rerun these analyses.

## Environment

Use the main requirements for the controller and weak-bus diagnostics. The optional `requirements-analysis.txt` adds ANDES 1.10.1 for converter-dynamics and continuation entrypoints. The archived stability interface audit records Python 3.10.20. ANDES 1.10.1 declares Python >= 3.10 and scipy <= 1.16.3 in its installed metadata; allow the package resolver to satisfy these constraints in a separate environment. The plotting scripts use Times New Roman from a Windows font path, so a CLI help check is not a figure-rendering compatibility test.

The original REGCA1 and REECA1 files were **unmodified ANDES 1.10.1 package sources**. Their recorded hashes agree with both the installed distribution RECORD and the archived analysis manifest:

| File within ANDES | SHA-256 |
|---|---|
| `andes/models/renewable/regca1.py` | `e14ecea1743409aaa5646e491234da944c392dd8591f9eb1b1ad2bd389c3e60c` |
| `andes/models/renewable/reeca1.py` | `d591875896b6bebd13785b4845cd03cb6d4cbea40232f3b036a4b5b302ac2ab2` |

No custom model patch is required. The archived run used an isolated ANDES installation and generated model code under its analysis runtime; the main controller environment was not upgraded.

## Archived outputs and inputs

In `Access-2026-52275_Supplementary_Material.zip`, the corresponding evidence is under:

- `results/weak_bus/`: rankings, sensitivity tables, numerical checks, and figure audits.
- `results/stability/`: dynamic summaries and per-case records, continuation checks, and `analysis_manifest.json`.

The stability scripts reconstruct their physical snapshots from the original seed-0 evaluation jobs `ej00001` (33 buses) and `ej00721` (141 buses). Their source paths point to `exp/revision_access_41572/evaluation/continuation_v02_io_recovery/jobs/<job>/attempt0001/result/`. Each requires `evaluation.json` and `trajectory/fixed_test_step_metrics.csv`, together with the feeder data and original environment configuration. A full replay needs those inputs arranged at the paths expected by the script. Installing dependencies alone does not populate them.

The dynamic study tests held supervisory commands with a benchmark converter and the algebraic feeder. It is not a closed-loop recurrent-policy simulation at the integration time step. The static study traces proportional load increases at fixed inverter dispatch. The archived protocol and per-case provenance record the parameters and operating snapshots.

## Entry-point checks

`round2_network_diagnostics_weak_bus.py`, `round2_stability_dynamic.py`, and `round2_stability_static.py` parse a standalone `--help` before calculating diagnostics. The weak-bus and dynamic scripts do not expose a `main` function for import. `--batch` runs analyses and should not be added to a help check.

`round2_stability_report.py` has no argument parser: passing `--help` still enters report generation and writes figures. It is an archived reporting program, not a safe help-check target. A successful help check establishes that the argument interface and its imports are available; it does not establish a new numerical reproduction.
