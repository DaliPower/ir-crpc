# Frozen experiment plan and portable preparation

`original_formal_plan.json` is the unchanged 160-run formal plan archived with
the accepted article. Its canonical `plan_sha256` is
`313da7791fd9592b1a2c7ef39492f379347cf3ebbdef9d52ee7d4453bb7145d5`.
The supplementary archive contains the identical file at
`protocol/formal/formal_plan.json`. The training source snapshot in that archive
contains all 68 source files bound by this plan. The unchanged `training.zip`
is included here and is extracted into an isolated runtime when preparing a run.

`artifacts/` contains the original bytes of 38 development gate evidence files,
two bound scenario pools, six screening scans, and two aggregate pools. These
48 files were copied from the completed experiments and checked against the
hashes already recorded in the frozen plan and pools. `bundle_manifest.json`
maps each historical path to its content-addressed file. Absolute paths inside
these original records describe the historical experiment; they are preserved
as provenance, not used as the new machine's data paths.

The matrix has eight variants, two networks, and ten independent seeds per
variant/network. `reference_B2` identifies IR-CRPC (proposed) with the reference
MATD3 implementation and risk-stratified training pool. The plan retains its
240,000-step budget, validation days 1000–1029, and test days 1030–1059.

## Check the archived material without training

From the repository root:

```sh
python -B scripts/check_reproduction.py
```

This verifies the archived plan, all 48 artifacts, and the 68 frozen source
files in `training.zip`. It does not establish that the dataset is installed.

## Prepare paths on a new machine

Each of the `case33_3min_final` and `case141_3min_final` data directories must
contain the original `load_active.csv`, `load_reactive.csv`, `pv_active.csv`, and
`model.p`. The repository includes the two network models. The six full-length
CSV profiles are about 2.72 GB in total and are not included in this bundle.
Use the dataset instructions in the repository README. The preparation command
requires the exact data hashes used by the frozen screening pools; shortened or
regenerated profiles will fail verification.

```sh
python -B scripts/prepare_reproduction.py --data-root /path/to/full/data
```

`--data-root` contains both case directories. It defaults to `data/` in this
repository. Verified files are copied into the generated runtime at
`runtime/environments/var_voltage_control/data/`, the location read by its
unchanged training environment. With
local data on the same filesystem, `--link-data` creates hard links instead of
copies; both names then refer to the same data, so keep the original files
unchanged.

The default output is `exp/revision_access_41572/reproduction/`. `--output` may
select a fresh child directory of `exp/revision_access_41572/`; existing output
directories are not overwritten. The command extracts the original 68 source
files into `runtime/` and creates relocated bound pools,
`formal_plan.portable.json`, and `relocation_manifest.json`. It then calls the
original frozen-plan validator in a separate process, using that runtime with
source checks enabled. This keeps the paper's training version separate from
the additional evaluation and ablation modules in the repository. No experiment
runs, and no source file in the repository root is replaced.

Only local paths and the hashes that depend on those paths change. Protocol
values, all 160 registered runs, pool rows, data hashes, source hashes, and
historical gate evidence remain unchanged. The generated plan is a documented
relocation for a new reproduction run, not the original historical plan.
After moving the checkout, prepare a new output directory because the runnable
plan contains resolved paths for its current location.

```sh
python -B scripts/check_reproduction.py --plan exp/revision_access_41572/reproduction/formal_plan.portable.json
```

## Training entry point (runs training only when invoked)

The following command starts one full training run and should be used only
after preparation succeeds. A fresh output directory is required.

```sh
cd exp/revision_access_41572/reproduction/runtime
python -B -m experiments.run_revision_training --plan ../formal_plan.portable.json --run-id reference_B2__case33_3min_final__seed0 --output exp/revision_access_41572/runs/reference_B2__case33_3min_final__seed0
```

Use `case141_3min_final` for the other network and seeds `0` through `9` for the
registered repetitions. The scripts in `scripts/` only prepare or check paths
and evidence; they never invoke this training entry point.
