# Mean Centering Removes Most of Muon's Advantage in Convolutional Networks

Code, raw results and figure scripts for the paper

> M. ur Rehman, S. M. Audu, H. Choi. *Mean Centering Removes Most of Muon's Advantage in Convolutional Networks.* Preprint, 2026.

## Main finding

In convolutional networks without normalization, Muon beats a tuned AdamW by a large margin (more than 30 points of CIFAR-100 test accuracy for a residual CNN). Batch normalization removes 52–80% of this gap, while GroupNorm and LayerNorm remove at most 31%. The responsible part of batch normalization is per-channel mean centering with gradients that flow through the batch mean. Without it, 23–60% of AdamW's update lies along the mean input direction, against 1–2% for Muon.

## Repository layout

```
notebooks/   one Jupyter notebook per experiment (the exact code that produced the results)
results/     raw per-seed results (JSON) written by the notebooks
scripts/     check_tables.py  - recomputes every number in Tables 1-7 from results/
             make_figures.py  - draws Figures 1-6 from results/
tests/       numerical checks of the statements "we verified numerically that ..." in the paper
figures/     the six figures of the paper (PDF and PNG)
```

## Experiments

| Paper | Notebook | Result file(s) | Seeds |
|---|---|---|---|
| Section 4, Table 1, Figure 1 (16 workloads, theory-based criteria) | `01_workloads_16.ipynb` | `results/01_workloads/results_final.json` | 5 |
| Section 5, Table 2, Figure 2 (none / BatchNorm / GroupNorm) | `02_norm_ablation.ipynb` | `results/02_norm_ablation/results_norm_partial.json` | 5 |
| Section 5, Table 3 (GroupNorm group sizes, LayerNorm) | `03_norm_mechanism.ipynb` | `results/03_norm_mechanism/results_mech.json` (part `A`) | 3 |
| Section 6, Table 4, Figure 3 (BatchNorm decomposition) | `04_bn_decomposition.ipynb` | `results/04_bn_decomposition/results_bnd.json` | 3 |
| Section 7, Table 5, Figure 4 (mean-direction fractions) | `05_mean_direction.ipynb` | `results/05_mean_direction/results_dd_final.json` | 1 |
| Section 9, Table 6, Figure 5 (gradient interventions) | `06_interventions.ipynb` | `results/06_interventions/results_proj_final.json` | 3 |
| Section 10, Table 7, Figure 6 (ResNet-18, augmentation, 30 epochs) | `07_resnet18.ipynb` | `results/07_resnet18/results_rob_final.json` | 2 |

Notebooks 05 and 06 reuse the learning rates tuned in notebook 04 for the configurations they share; these values are written at the top of each notebook (`TUNED`), and new configurations are tuned with the same protocol.

Every notebook is self-contained: it defines the data loading, the models, Muon and AdamW, the tuning protocol, the run loop and the analysis. All tuning runs use a separate seed (100); learning rates and weight decay are selected by the final training loss (the ResNet-18 learning rate by the test accuracy of a separate 10-epoch run, as stated in the paper).

## Reproduce the tables and figures from the saved results

No GPU is needed for this step.

```bash
pip install -r requirements.txt
python scripts/check_tables.py    # prints each table value, computed vs. printed in the paper
python scripts/make_figures.py    # writes figures/fig1_workloads.pdf ... fig6_resnet18.pdf
```

`check_tables.py` compares 232 numbers with the values printed in the paper and exits with an error if any of them differs.

## Numerical checks

```bash
python tests/test_numerical_checks.py    # or: pytest tests/
```

The checks load the definitions directly from the notebooks and run on small random tensors (CPU, no download). They verify that

* the detached-statistics variant gives the same output as BatchNorm, while its input gradient no longer sums to zero per channel; centering-only and scaling-only do what they state (Section 6);
* mean-signal removal reproduces exactly the gradient computed from centered inputs, and the data-mean and kernel-mean projections remove the intended directions (Section 9);
* the DCT re-parameterization computes the same function as the plain convolution, and the ResNet-18 has about 11.2 million parameters (Section 10);
* Propositions 1–3 hold on random instances (Section 8).

## Rerun the experiments

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

* A CUDA GPU is strongly recommended. CIFAR-10, CIFAR-100 and MNIST are downloaded automatically by `torchvision`; the Tiny Shakespeare corpus is downloaded from Karpathy's `char-rnn` repository.
* Each notebook has a `QUICK` flag at the top. `QUICK = True` runs a small smoke test in a few minutes; `QUICK = False` (default) runs the full experiment of the paper.
* Long notebooks save a checkpoint after every finished configuration (for example `results_norm_partial.json`, `results_rob.json`) and resume from it if they are restarted.
* The last cell of each notebook packs the results and figures into a zip file for download.
* On one GPU, a 30-epoch ResNet-18 run took about 2.3 minutes for AdamW, 3.0 minutes for AdamW + DCT and 5.3 minutes for Muon.

Results can differ slightly from the saved ones across GPUs and library versions because of non-deterministic GPU kernels.

## Requirements

Python 3.10 or newer, PyTorch 2.x with `torch.func` (the experiments used PyTorch 2.11), torchvision, NumPy and Matplotlib. See `requirements.txt`.

## Citation

```bibtex
@article{urrehman2026meancentering,
  title   = {Mean Centering Removes Most of {Muon}'s Advantage in Convolutional Networks},
  author  = {ur Rehman, Maaz and Audu, Shuaibu Muhammad and Choi, Hayoung},
  journal = {Preprint},
  year    = {2026}
}
```

## License

MIT License, see `LICENSE`.

## Contact

Hayoung Choi (corresponding author), Department of Mathematics, Kyungpook National University: hayoung.choi@knu.ac.kr
