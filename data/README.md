# Data: Twitter15 and Twitter16

The data are not included in this repository. Download them from the RvNN repository of Ma et al. (2018):

    git clone https://github.com/majingCUHK/Rumor_RvNN.git data/Rumor_RvNN

The code uses:
- `Rumor_RvNN/resource/data.TD_RvNN.vol_5000.txt`: every post of every cascade, with its parent and its words (5,000-word vocabulary)
- `Rumor_RvNN/resource/Twitter15_label_All.txt`, `Twitter16_label_All.txt`: labels (non-rumour, false, true, unverified)
- `Rumor_RvNN/nfold/`: the five standard train/test folds of each dataset

| Dataset | Cascades | Non-rumour | False | True | Unverified | Folds (train / test) |
|---|---|---|---|---|---|---|
| Twitter15 | 1,490 | 374 | 370 | 372 | 374 | 5 × (1,194 / 296) |
| Twitter16 | 818 | 205 | 205 | 207 | 201 | 5 × (655 / 163) |

References:
- Ma, J., Gao, W., & Wong, K.-F. (2017). Detect rumors in microblog posts using propagation structure via kernel learning. ACL 2017, 708–717. https://doi.org/10.18653/v1/P17-1066
- Ma, J., Gao, W., & Wong, K.-F. (2018). Rumor detection on Twitter with tree-structured recursive neural networks. ACL 2018, 1980–1989. https://doi.org/10.18653/v1/P18-1184
