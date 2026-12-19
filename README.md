# DV-GCAF-LF: Weighted Late Fusion of a Dual-View Propagation Network and a Lexical SVM for Early Fake News Detection on Twitter

Code, notebooks, results and figures for the paper:

> K. Varalakshmi, P. M. Ashok Kumar, M. Koteswara Rao, Lakshmi Harika Palivela and S. Raghavendran. *DV-GCAF-LF: Dual-View Propagation Learning with Lexical Late Fusion for Early Fake News Detection on Twitter.* Submitted to the Journal of Computer Science (manuscript 9941-JCS).

![DV-GCAF-LF architecture](figures/fig1_architecture.png)

## Method in brief

- **DV-GCAF** (propagation branch) reads each Twitter cascade in two views:
  - a **temporal view**: multi-head-attention BiLSTM over the posts in arrival order;
  - a **structural view**: bidirectional (top-down and bottom-up) graph attention over the reply tree, with root enhancement;
  - the two views are linked by gated cross-view co-attention.
- **Lexical branch**: RBF-kernel SVM on TF-IDF of all visible posts, with Platt-scaled probabilities.
- **Weighted late fusion**: `P = α·P_neural + (1−α)·P_SVM`. For every test fold, α is chosen on the other four folds only.
- **Hyper-parameters**: tuned with a hybrid whale / grey-wolf optimiser (HW-GWO), selected after a same-budget comparison with random search, grid search, WOA and W-MVO.

## Main results (5 standard folds, accuracy %)

| Model | Twitter16 | Twitter15 |
|---|---|---|
| RBF-SVM (TF-IDF) alone | 82.2 | 83.6 |
| DV-GCAF alone | 77.8 | 77.3 |
| RvNN + SVM | 82.9 | 84.5 |
| BiGCN + SVM | **85.6** | 84.1 |
| **DV-GCAF-LF** | 84.4 (p = 0.025 vs SVM) | 84.9 (p = 0.040 vs SVM) |
| DV-GCAF-LF, structural view only | 85.5 (p = 0.001 vs SVM) | **85.3** (p = 0.005 vs SVM) |

p values: exact McNemar test on the pooled test predictions. Early detection from the first 5 posts on Twitter16: 78.7% (structural view + SVM) against 72.4% for the SVM alone. Full tables: `results/tables/`; full discussion: the paper.

![Early detection](figures/fig_early_detection.png)

## Repository layout

```
src/
  dvgcaf.py            DV-GCAF, its four ablations, data loading, 5-fold training and evaluation, early detection
  baselines_nn.py      RvNN (Ma et al., 2018) and BiGCN (Bian et al., 2020), re-implemented
  baseline_classic.py  LR, SVM (linear, poly-3, RBF, sigmoid), Naive Bayes, KNN (5/10/15), Random Forest on TF-IDF
  search.py            random / grid / WOA / HW-GWO / W-MVO hyper-parameter search (same budget, inner 3-split CV)
  fusion.py            late fusion of each neural model with the RBF-SVM; saves per-fold probabilities
  pheme.py             PHEME loader and leave-one-event-out evaluation (not used in the paper's results)
scripts/
  crossfold_fusion.py  cross-fold choice of α, fused metrics, early detection and McNemar tests (Tables 7-10)
notebooks/
  Part1_Kaggle.ipynb   classical baselines + neural models with default settings
  Part2_Kaggle.ipynb   optimiser comparison on DV-GCAF (Twitter16)
  Part3_Kaggle.ipynb   HW-GWO tuning of RvNN, BiGCN, DV-GCAF; tuned ablations and early detection
  Part4_Kaggle.ipynb   late fusion with the SVM; saves probs.zip
results/
  logs/                complete Kaggle logs of Parts 1-4 (every number in the paper can be traced here)
  tables/              CSV tables (classical and default models, fused results per fold and averaged, McNemar tests)
  probs.zip            per-fold class probabilities of every model and the SVM (input of scripts/crossfold_fusion.py)
figures/               the four figures of the paper
data/README.md         how to obtain Twitter15/16
```

## Requirements

Python 3.10 or newer. A GPU is recommended for the neural models (the paper used one NVIDIA Tesla T4 on Kaggle).

```bash
pip install -r requirements.txt
```

## Data

Twitter15 and Twitter16 (Ma et al., 2017) with the five standard folds released with RvNN (Ma et al., 2018). See `data/README.md`.

```bash
git clone https://github.com/majingCUHK/Rumor_RvNN.git data/Rumor_RvNN
```

## Reproducing the paper

**Option A: Kaggle (as in the paper).** Run the notebooks in `notebooks/` in order, each with *Accelerator: GPU T4 x2*. Before running each part, use *Add Input* to attach the output of the previous part. If internet is off, upload the Rumor_RvNN folder as a Kaggle dataset first. Approximate run times on a T4: Part 1, about 1.2 h; Part 2, 2 h; Part 3, 6 h; Part 4, 1.6 h.

**Option B: command line** (run from `src/`):

```bash
cd src
D=../data/Rumor_RvNN

# Classical baselines (Table 4)
python baseline_classic.py --data_dir $D --dataset Twitter16 --mode root
python baseline_classic.py --data_dir $D --dataset Twitter16 --mode all

# Neural models with default settings (Table 5)
python dvgcaf.py --data_dir $D --dataset Twitter16 --variant full --early_list 5,10,20,40
python dvgcaf.py --data_dir $D --dataset Twitter16 --variant bigcn     # rvnn, seq_only, graph_only, concat_fusion, no_gate

# Optimiser comparison (Figure 2): random, grid, woa, hwgwo, wmvo
python search.py --data_dir $D --dataset Twitter16 --variant full --optimizer hwgwo \
       --agents 6 --iters 4 --search_epochs 20 --out hp_Twitter16_full_hwgwo
python dvgcaf.py --data_dir $D --dataset Twitter16 --variant full --hp hp_Twitter16_full_hwgwo_only.json

# Tuning of each model (Table 6): same search for --variant rvnn and --variant bigcn
# Late fusion with the SVM (Tables 7-10); expects hp_<dataset>_<model>_hwgwo_only.json from the searches
python fusion.py --data_dir $D --dataset Twitter16 --variants rvnn,bigcn,full,concat_fusion,no_gate,graph_only,seq_only
cd ..
```

Repeat the commands with `--dataset Twitter15`.

**Option C: fusion results only (seconds, no GPU).** Recompute Tables 7-10 from the saved probabilities:

```bash
unzip results/probs.zip -d results/
python scripts/crossfold_fusion.py --probs results/probs --out results/tables
```

## Notes

- RvNN and BiGCN are re-implementations, trained on the same folds, node features, tuning budget and schedule as DV-GCAF. Their accuracies can differ from the originally published numbers, which used other splits.
- Every run uses one random seed per fold (seed = fold index).
- PHEME was not evaluated in the paper. `src/pheme.py` is included for future work.

## Citation

```bibtex
@article{varalakshmi_dvgcaflf,
  title   = {DV-GCAF-LF: Dual-View Propagation Learning with Lexical Late Fusion for Early Fake News Detection on Twitter},
  author  = {Varalakshmi, K. and Ashok Kumar, P. M. and Koteswara Rao, M. and Palivela, Lakshmi Harika and Raghavendran, S.},
  note    = {Under review},
  year    = {2026}
}
```

## Licence

Code: MIT (see `LICENSE`). The Twitter15/16 data are not redistributed here; they belong to their original authors (Ma et al., 2017, 2018).
