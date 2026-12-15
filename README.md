# PairDTA

**Learning drug–target affinity and ligand rankings from matched experimental pairs**

<p align="center">
  <img src="assets/pairdta.svg" alt="PairDTA uses a shared drug–protein scorer for pointwise supervision, matched ligand comparisons and PINK1 ranking" width="660"/>
</p>

PairDTA scores a ligand and a protein with one shared neural network. For a pair of ligands measured against the same protein, the difference between their scores predicts the direction and magnitude of the affinity change. The model combines frozen Ouroboros M1c and ESM-2 3B features through a gated interaction layer.

Pair supervision improved general ranking accuracy from **60.75% to 63.12%** on the internal test split. Adding a dedicated activity-cliff stream gave **63.84%** accuracy on 437 strong-cliff pairs. The pointwise objective gave the lowest absolute error among the three objectives.

## 🚀 Run PairDTA on CPU

Use Python 3.10 and run the commands from the repository root. After installation the example runs offline on CPU. It includes a fitted PairDTA checkpoint and eight held-out ligand pairs.

```bash
git clone https://github.com/Shihang-Wang-58/PairDTA.git
cd PairDTA
conda create -n pairdta python=3.10 -y
conda activate pairdta
python -m pip install -r requirements.txt
python -m pairdta demo
```

The demo checks all 16 scores against the original predictions. Its first row should read approximately `8.6049  8.3766  0.2283`. A positive difference ranks ligand *i* above ligand *j*.

## 📊 Reproduce the benchmarks

### Davis and KIBA

```bash
python -m pairdta fetch classic
python -m pairdta evaluate classic
```

| Dataset | Training rows | Test rows | MSE ↓ | Concordance index ↑ |
| ------- | ------------: | --------: | -----: | -------------------: |
| Davis   |        25,046 |     5,010 | 0.2049 |               0.9005 |
| KIBA    |        98,545 |    19,709 | 0.1303 |               0.8902 |

### MoleculeACE

```bash
python -m pairdta fetch moleculeace
python -m pairdta evaluate moleculeace
```

| Method              | All molecules, RMSE ↓ | Cliff molecules, RMSE ↓ |
| ------------------- | ---------------------: | -----------------------: |
| PairDTA             |                 0.7073 |                   0.7908 |
| ECFP4 random forest |                 0.6874 |                   0.7840 |

Each of the 30 tasks receives equal weight. The official test splits contain 9,802 observations, including 3,790 cliff molecules. The forest uses a fixed local configuration.

Both public benchmarks use the same PairDTA training recipe (`online_matched`, seed 42). Each task starts with fresh trainable parameters. Training selects the duration on a validation partition inside the original training set, then refits on the entire training set. The reference ligand is drawn from training history and scored with the current model.

The default commands run the PairDTA checkpoints and recompute the controls from saved predictions. To run the pointwise and cached-reference checkpoints as well, use

```bash
python -m pairdta fetch refit-controls
python -m pairdta evaluate classic --controls
python -m pairdta evaluate moleculeace --controls
```

### Internal affinity and activity-cliff evaluation

```bash
python -m pairdta fetch internal-test weights
python -m pairdta evaluate internal --replay
python -m pairdta evaluate internal
python -m pairdta intervals
```

| Training objective or baseline    | RMSE ↓ | Macro Spearman ↑ | General pairs ↑ | Cliff panel ↑ | Strong cliffs ↑ |
| --------------------------------- | ------: | ----------------: | ---------------: | -------------: | ---------------: |
| Pointwise                         |  1.0522 |            0.3272 |           0.6075 |         0.5277 |           0.5744 |
| Pointwise + general pairs         |  1.1075 |            0.3221 |           0.6312 |         0.5891 |           0.5957 |
| **PairDTA** (+ cliff pairs) |  1.1181 |            0.3173 |           0.6233 |         0.5513 |           0.6384 |
| MLP-Concat                        |  1.1405 |            0.2940 |           0.6053 |         0.5182 |           0.5538 |
| DeepDTA                           |  1.2218 |            0.2355 |           0.5821 |         0.5411 |           0.5400 |
| MolTrans                          |  6.8708 |            0.2299 |           0.5845 |         0.5551 |           0.6240 |

Each row averages seeds 1, 42 and 2026. General and cliff-panel accuracy are averaged over targets. Strong-cliff accuracy pools all 437 pairs. The MolTrans RMSE includes extreme predictions from seed 1. See [per-metric standard deviations](results/internal.csv) and [paired bootstrap intervals](results/paired_intervals.csv).

`--replay` recomputes the original tables from saved predictions. Running without this flag checks every PairDTA score against the archive and reports fresh metrics. Use `--device cuda` to match the training hardware. CPU floating-point changes can alter ranks among nearly tied scores. The three internal baselines and the random forest use archived predictions for evaluation.

## ⚙️ Train with the paper settings

The internal split contains ChEMBL and BindingDB Ki/Kd observations. PairDTA learns from individual measurements and from comparisons matched by experimental context, protein state and measurement type. A strong cliff links two ligands from the same scaffold series with ECFP4 Tanimoto similarity ≥ 0.80 and an absolute pAffinity difference ≥ 1.5.

```bash
python -m pairdta fetch internal-train internal-test
python -m pairdta audit
python -m pairdta train --smoke
python -m pairdta train --variant pairdta_r_cliff --seed 42 --device cuda
```

For the internal ablations, choose `pairdta_p` or `pairdta_r`. Use seeds 1, 42 and 2026 for each objective. The [internal configuration](configs/internal.yaml) gives the stream and loss weights. Validation selects a checkpoint by target-macro Spearman, then lower RMSE, then earlier update.

For public benchmarks, fetch the corresponding data above and specify the task name.

```bash
python -m pairdta refit davis --device cuda
python -m pairdta refit kiba --device cuda
python -m pairdta refit CHEMBL1862_Ki --device cuda
```

Select `--condition pointwise` or `--condition cached_history` for the controls. To fit the forest, install `requirements-rf.txt` and pass `--condition ecfp_rf` on a MoleculeACE task. Each training run requires a fresh output directory under `runs/fit/`. Short checks use `--smoke` and write under `runs/smoke/`.

## Score your own features

```bash
python -m pairdta score examples/pairs.npz --output runs/scores.parquet
```

Supply a NumPy archive with `drug` (N × 2,048, Ouroboros M1c) and `protein` (N × 2,560 or one 2,560-vector, ESM-2 3B). Row order is preserved. The default checkpoint predicts pAffinity. Higher scores indicate stronger predicted binding. Use `--checkpoint` to select another exported scorer.

## 📁 Data and project structure

- [pairdta/](pairdta/) contains the scorer, objectives, training code and evaluation commands.
- [configs/](configs/) contains the experiment settings and SHA-256 manifests.
- [results/](results/) contains the reported tables, control conditions and checkpoint index. Files prefixed `frozen_` summarize separate transfer experiments.
- [DATA.md](DATA.md) describes source versions, download sizes, evaluation units and the scope of each command.

The repository includes the CPU example. Larger files are fetched by name from [GitHub Releases](https://github.com/Shihang-Wang-58/PairDTA/releases/tag/v1.0.0). Use `--local /path/to/release-assets` with `fetch` for ZIP files already on disk. The public benchmark labels come directly from their providers.

```bash
python -m unittest discover -s tests -v
python -m pairdta --help
```

## Acknowledgments

We thank the teams behind [Ouroboros](https://github.com/Wang-Lin-boop/Ouroboros), [ESM](https://github.com/facebookresearch/esm), [ChEMBL](https://www.ebi.ac.uk/chembl/), [BindingDB](https://www.bindingdb.org/), [DeepDTA](https://github.com/hkmztrk/DeepDTA) and [MoleculeACE](https://github.com/molML/MoleculeACE) for their models, data and evaluation protocols.
