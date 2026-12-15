# PairDTA data and reproducibility

## Choose a download

Each name below is accepted by `python -m pairdta fetch`. Download only the groups needed for an experiment. The [asset manifest](configs/assets.json) records file sizes, archive hashes and every extracted SHA-256. The [upstream manifest](configs/sources.json) pins the 36 source files used to recover public labels and fold assignments.

| Group | ZIP size | Contents |
| --- | ---: | --- |
| classic | 28.5 MB | Davis and KIBA indices, features, two primary checkpoints and reference scores |
| moleculeace | 390.6 MB | 30 task indices, features, 30 primary checkpoints and reference scores |
| refit-controls | 435.5 MB | Pointwise and cached-reference checkpoints for all 32 tasks |
| internal-test | 227.6 MB | Test observations, pairs, feature matrices and 18 prediction vectors |
| internal-train | 1.20 GB | Training and validation observations, pairs and indexed features |
| weights | 61.5 MB | Three training objectives × three seeds on the internal data |
| pink1 | 3.2 MB | Feature panel for 53 queries, reference indicator and sorted catalog scores |

Sizes are decimal. Allow about 6 GB for all ZIP files and their extracted contents. Downloads are cached under `downloads/`. Extracted data live under `data/`. Use the same group names with `python -m pairdta verify` for an integrity check. Put a local copy of the seven ZIP files in one directory to use `--local`. A mirror can be supplied via `--base-url`.

## Internal observations and pairs

The processed equilibrium-affinity subset derives from [ChEMBL 36](https://www.ebi.ac.uk/chembl/) and [BindingDB, April 2026](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp). Changes include parent-structure standardization, aggregation of replicate measurements, conversion to pAffinity, experimental-context matching, pair selection and partitioning. Keep source attribution and upstream terms with the data, including [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) for ChEMBL-derived content. Source identifiers are retained in the point tables. This release starts at fixed processed splits and frozen features.

| Split | Observations | General pairs | Cliff panel |
| --- | ---: | ---: | ---: |
| Train | 889,975 | 137,068 | 3,932 |
| Validation | 108,906 | 67,805 | 1,946 |
| Test | 119,270 | 37,885 | 2,947 |

Each pair contains zero-based row indices `i` and `j` into its own split's point table. The point columns `molecule_index` and `protein_index` address that split's matrices. The pair tables preserve exact context, series, group and cliff flags. The score difference and label both use *i* minus *j*. The audit checks observation and cliff-series disjointness. A protein may occur in multiple splits.

The model fits point labels with Huber loss. Each pair stream combines ranking BCE, auxiliary delta Huber and scalar-difference Huber with weights 1, 0.5 and 0.25. The cliff stream has a further multiplier of 0.25. Pairs below an absolute difference of 0.1 are excluded from ranking. This leaves 35,180 general pairs and 1,941 cliff-panel pairs for ordering. The full cliff panel includes similar non-cliff controls.

Target-macro Spearman includes targets with at least two rows and distinct labels. Constant predictions receive zero on an eligible target. The paired intervals use 5,000 bootstrap replicates conditional on the three fitted seeds. The primary unit is the target. The additional series estimates are sensitivity analyses. These descriptive intervals have no multiplicity adjustment.

## External tasks

- [DeepDTA](https://github.com/hkmztrk/DeepDTA/tree/a546a8433a6822e958f36171c4356ad6f414d623/data) supplies Davis and KIBA matrices and setting-1 folds. The loader verifies each original matrix before decoding it. Davis uses pKd and KIBA retains its released score. Fold 0 selects the training duration.
- [MoleculeACE](https://github.com/molML/MoleculeACE/tree/main/MoleculeACE/Data/benchmark_data) supplies the original CSVs. We retain row order, duplicate structures, splits and cliff flags. The inner validation partition uses 20% of each training task. The official cliff metric is RMSE over flagged test molecules. The internal cliff metric measures pair ordering.
- These refits use centered labels, MSE and a training-only reference history. The relative loss ramps up after two warm-up epochs. The main condition refreshes the reference features without dropout or gradients. The control reuses cached features. No ChEMBL/BindingDB supervised checkpoint initializes a public refit.

## Reproduction scope

The bundled demo uses the internal full-objective scorer at seed 42. All checkpoint metadata are in [checkpoints.csv](results/checkpoints.csv). The release contains trained scoring weights and cached embeddings. Encoder weights, raw database reconstruction, internal baseline training pipelines and full commercial compound identities are outside this distribution. Frozen transfer CSVs provide summary results only.

The validation environment used Python 3.10.20 and PyTorch 2.10.0 with CUDA 12.8. With a batch size of 256, CUDA reproduced all nine internal prediction vectors exactly on the validation machine. CPU inference can change floating-point ties. Use `--replay` for the original tables. Fresh training is device-sensitive. On CHEMBL1862_Ki, the CUDA refit selected 38 epochs and reproduced both archived RMSEs. A CPU fit selected 92 epochs.

PINK1 scores are computational predictions. The catalog statistic compares the stored maximum across structures for each procurement ID with the archived full-precision MTK-458 score. For the panel, all three models run again. The screening command does not regenerate the commercial library.

## Attribution

The cached vectors were produced with [Ouroboros M1c](https://github.com/Wang-Lin-boop/Ouroboros) and [ESM-2 3B](https://huggingface.co/facebook/esm2_t36_3B_UR50D). The original datasets and pretrained resources retain their respective terms. Please cite the corresponding providers when using these resources.
