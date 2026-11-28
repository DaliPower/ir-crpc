# IR-CRPC: Integrated Risk-Oriented Coordinated Reactive Power Control

Code for the paper *"Integrated Risk-Oriented Coordinated Reactive Power Control for High-Penetration Photovoltaic Distribution Networks"*, accepted for publication in **IEEE Access** on **26 November 2026**.

## Framework Overview

![IR-CRPC Framework](figures/framework.png)

IR-CRPC coordinates reactive power across multiple PV inverters on radial distribution feeders using zone-limited observations and capacity-feasible action mapping:

- **Offline QSTS screening** characterizes voltage risk and identifies weak buses
- **Dec-POMDP formulation** with zone-based observations
- **Capacity-feasible action mapping** enforces inverter P-Q limits
- **CTDE policy learning** with an adapted MATD3 reference solver
- **Frozen evaluation protocol** with chronological data splits

## Architecture

![CTDE Architecture](figures/ctde_architecture.png)

The adapted MATD3 reference uses decentralized execution (zone observations only) with centralized training using independent twin critics. Actor and target updates occur every two critic optimizer steps.

## Weak-Bus Diagnosis

![Weak-Bus Ranking](figures/weak_bus.png)

Training-period voltage risk ranking across both feeders (7,984 snapshots per network, κ = 1.5, q = 0). On the 141-bus feeder, the ten highest-risk buses all lie in zone 4; only bus 86 hosts a co-located PV inverter.

## Training Dynamics

![Training Curves](figures/training_curves.png)

Training convergence of the adapted MATD3 reference under B2 sampling: ten independent seeds per network, 240,000 environment steps per run.

## Control Effect

![VRate Reduction](figures/vrate_reduction.png)

Signed VRate reduction at each matched timestamp (zero-reactive baseline minus the mean of ten reference-B2 policies). Blue = improvement, red = deterioration.

## Converter-Level Stability

![Stability Response](figures/stability_response.png)

Under nominal parameters, the WECC-modeled converters settle to held reactive-power commands in 0.315–0.440 s. The effective spectral abscissa ranges from −10 to −9.5207 s⁻¹ at the tested operating points.

## Data

The two network topology files and the inverter-parameter tables are included in `data/`. The PV and load time series are available from the [MAPDN benchmark](https://github.com/Future-Power-Networks/MAPDN) and its [dataset page](https://huggingface.co/datasets/hsvgbkhgbv/Multi-Agent-Power-Distribution-Networks). Download `voltage_control_data.zip` and extract the two case directories to a local data folder:

```text
/path/to/voltage_control_data/
├── case33_3min_final/
│   ├── model.p
│   ├── pv_active.csv
│   ├── load_active.csv
│   └── load_reactive.csv
└── case141_3min_final/
    ├── model.p
    ├── pv_active.csv
    ├── load_active.csv
    └── load_reactive.csv
```

The preparation command below checks all eight files against the hashes used in the frozen experiments. Inverter parameters for the implemented configuration are in `data/case*_inverter_parameters.csv`. Generated datasets, checkpoints and run outputs are excluded from Git.

## Requirements

Python 3.10 or later and the packages in `requirements.txt` are required for the learning code. Install the test dependencies to run the checks:

```bash
python -m pip install -r requirements-test.txt
```

Converter simulations also require ANDES 1.10.1. See [analysis reproduction notes](docs/analysis_reproduction.md) for the separate analysis dependencies and inputs.

## Repository Structure

```text
ir-crpc/
├── agents/                 # MLP and recurrent actors
├── critics/                # Critic networks and mixers
├── environments/           # MAPDN-based voltage-control environment
├── models/                 # MATD3, MADDPG, MAPPO and FAC-MADDPG
├── learning_algorithms/    # Optimizers and training logic
├── utilities/              # Replay, training and action mapping
├── args/                   # Default, environment and solver configurations
├── experiments/            # Training, evaluation and analysis entry points
├── reproduction/           # Original frozen plan, source snapshot and evidence
├── scripts/                # Preparation and checks that do not train policies
├── manuscript_revision/    # Python reporting helpers only
├── tests/                  # Protocol and implementation tests
└── CITATION.cff            # Paper citation for GitHub
```

## Quick Start

Run the following commands from the repository root.

### Check the code without running experiments

```bash
python scripts/check_entrypoints.py
python scripts/check_reproduction.py
python -m pytest -q tests/test_ir_crpc_action_mapping.py tests/test_revision_environment_protocol.py tests/test_revision_run_plan.py
```

These commands check CLI parsing, source and protocol hashes, action mapping and environment rules. They do not train a policy or reproduce the numerical results.

### Prepare the frozen experiment

```bash
python scripts/prepare_reproduction.py --data-root /path/to/voltage_control_data
python scripts/check_reproduction.py --plan exp/revision_access_41572/reproduction/formal_plan.portable.json
```

Preparation copies the verified data and extracts the original 68-file training snapshot into `exp/revision_access_41572/reproduction/runtime/`. Use `--link-data` instead of copying when the dataset and repository are on the same filesystem and the local dataset will remain unchanged.

The original plan is retained in `reproduction/original_formal_plan.json`. The prepared plan records its derivation and changes only file locations and the hashes that depend on those locations. It retains all 160 run definitions, data splits, budgets, seeds, reward settings and frozen training-source hashes. The separate runtime keeps later ablation modules from changing the original source-manifest boundary. Details are in the [reproduction guide](reproduction/README.md).

### Train a policy when needed

After preparation and verification, use the generated runtime and an explicit run ID. This command starts a new 240,000-step run:

```bash
cd exp/revision_access_41572/reproduction/runtime
python -m experiments.run_revision_training --plan ../formal_plan.portable.json --run-id reference_B2__case33_3min_final__seed0 --output exp/revision_access_41572/reproduction_run/reference_B2__case33_3min_final__seed0
```

The full run list is stored in the prepared plan. Use a fresh output directory for each run. The repository-root training entry point is also available for development; the archived formal plan must be run from its matching frozen runtime.

### Evaluation and other analyses

Evaluation requires trained checkpoints and the associated run manifests. From the repository root, inspect the CLI arguments before supplying those inputs:

```bash
python -m experiments.revision_evaluation --help
python -m experiments.round2_ablation --help
python -m experiments.round2_network_diagnostics_weak_bus --help
```

The analysis scripts retain their research workflow paths. See [analysis reproduction notes](docs/analysis_reproduction.md) for their additional inputs. The entry-point checks above do not run evaluation, converter simulations or figure generation.

## Key Results

| Metric | 33-bus | 141-bus |
|--------|--------|---------|
| Reference VRate (mean, 10 seeds) | 0.696% | 0.587% |
| OPF VRate | 0.281% | 0.331% |
| Droop VRate | 0.000% | 0.000% |
| CPU inference per step | 0.16–0.20 ms | 0.16–0.20 ms |
| Q settling time (nominal WECC cases) | 0.315–0.415 s | 0.410–0.440 s |

## Citation

If you use this code, please cite the associated paper:

X. Song, Y. Wu, R. Mu, Y. Yang, and H. Zhang, “Integrated Risk-Oriented Coordinated Reactive Power Control for High-Penetration Photovoltaic Distribution Networks,” *IEEE Access*, accepted for publication on November 26, 2026.

```bibtex
@article{song2026ircrpc,
  title={Integrated Risk-Oriented Coordinated Reactive Power Control
         for High-Penetration Photovoltaic Distribution Networks},
  author={Song, Xiaolong and Wu, Yangyang and Mu, Runzhi and Yang, Ying and Zhang, Haoli},
  journal={IEEE Access},
  year={2026},
  note={Accepted for publication, November 26, 2026}
}
```

Machine-readable entries are provided in [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib). DOI, volume and page numbers will be added when assigned.

## Acknowledgments and License

This project builds upon the [MAPDN benchmark](https://github.com/Future-Power-Networks/MAPDN) by Wang et al. The upstream MIT license and copyright notice are retained in [LICENSE](LICENSE).
