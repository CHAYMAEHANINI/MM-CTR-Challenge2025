# Multimodal CTR Prediction on MicroLens-1M

A two-stage solution for the **Multimodal CTR Prediction Challenge** (WWW 2025 EReL@MIR Workshop).
Stage 1 learns a 128-dimensional embedding for every video. Stage 2 uses these embeddings to predict
whether a user will click a video.

| | |
|---|---|
| **Challenge tasks covered** | Task 1 (item embeddings), Task 2 (CTR model), Task 1&2 (both together) |
| **Metric** | AUC |
| **Final model** | Stage 1 item tower + Stage 2 CTR model (history Transformer, target attention, DCN-v2 head), averaged over the seeds listed in `SEEDS` |
| **Validation AUC** | Printed by the notebook at the end of Cell 8 (see [Section 5](#5-results)) |
| **Framework** | PyTorch, trained on one Kaggle GPU (T4 or P100) |

---

## Table of Contents

1. [Overview](#1-overview)
2. [Dataset](#2-dataset)
3. [Architecture](#3-architecture)
4. [Hyperparameters](#4-hyperparameters)
5. [Results](#5-results)
6. [Reproducibility](#6-reproducibility)
7. [References](#7-references)

---

## 1. Overview

### Problem

Short-video platforms must decide which videos to show to each user. A common way to do this is
**click-through rate (CTR) prediction**: given a user and a candidate video, predict the probability that
the user clicks it.

Videos contain more than an ID. Each video has a title, a cover image and tags. Using this
**multimodal content** helps the model in two important cases:

* **Rarely shown videos.** The model can still understand them from their content.
* **New users.** The model can understand a user from the content of the videos in their history.

The challenge asks participants to build the best multimodal CTR pipeline on the MicroLens-1M dataset.

### Tasks

| Task | What must be built | How it is evaluated |
|---|---|---|
| **Task 1: Multimodal item embedding** | A model that turns the content of each video into a 128-d vector | The vectors are plugged into a fixed CTR model, and the AUC is measured |
| **Task 2: Multimodal CTR modeling** | A CTR model that uses the provided item embeddings | AUC on the test set |
| **Task 1&2: Both together** | An embedding model **and** a CTR model, trained separately | AUC on the test set |

### Goal

The goal of this project is the **Task 1&2** setting:

1. Learn item embeddings that capture what users actually watch next (Stage 1).
2. Build a CTR model that uses these embeddings together with the user's history (Stage 2).
3. Report the validation AUC of every model and of the final average.

### Challenge rules

* Only the data of the challenge is used (no external data).
* Only open-source models and the features provided in the dataset are used.
* The embedding model is **not** trained end-to-end with the CTR model. It is trained first and then frozen.
* The CTR model is a neural network. No tree models are used.

Two choices of the notebook deserve attention, because the challenge rules do not describe them clearly.
Each can be switched off in Cell 1:

| Choice | Setting in Cell 1 | How to remove it |
|---|---|---|
| Item ID given to the Stage 1 model | `USE_ID = True` | `USE_ID = False` |
| Final score is the average of several models trained with different seeds | `SEEDS = [2025, 2026, 2027]` | `SEEDS = [2025]` (one model, one set of predictions) |

### Configuration switches

All the important settings are in Cell 1 of the notebook. The optional components of the model are:

| Switch | What it does | Default |
|---|---|---|
| `USE_ID`, `ID_DROP` | Adds a learned item-ID embedding to the item tower. It is hidden at random during training (probability 0.3) | on, 0.3 |
| `ALIGN_W` | Weight of the BERT-CLIP alignment loss (0 = off) | 0.1 |
| `USE_CLUSTER`, `N_CLUSTERS` | Adds a k-means cluster id of the item to its representation in Stage 2 | on, 256 |
| `USE_DCN` | Adds a DCN-v2 cross network (3 layers) before the MLP head | on |
| `SEEDS` | One Stage 2 model per seed, predictions are averaged | 2025, 2026, 2027 |

---

## 2. Dataset

The project uses **MicroLens-1M (x2 split)**, a content-driven micro-video recommendation dataset
(`reczoo/MicroLens_1M_x2`).

### Size

| Split | Rows | Impressions (5 rows each) |
|---|---:|---:|
| Train | 6,155,540 | 1,231,108 |
| Validation | 340,220 | 68,044 |
| Test (no labels) | 343,025 | 68,605 |

| Item statistics | Value |
|---|---:|
| Rows in the item table (row 0 is the padding item) | 91,718 |
| Tag vocabulary | 11,740 |
| Tags per video | 5 |

### Fields

| Field | Description |
|---|---|
| `user_id`, `timestamp` | The user and the time of the impression |
| `item_id` | The candidate video |
| `hist_seq` | The last 50 videos in the user's history before this impression (oldest first, zero padded) |
| `likes_level`, `views_level` | Popularity level of the candidate video (11 levels each) |
| `label` | 1 if the user clicked the candidate, otherwise 0 |
| `item_tags` | Five tag ids for each video |
| `item_emb_d128` | The official 128-d item embedding (not used by the model) |
| BERT text vector | 768-d vector of the video title |
| CLIP image vector | 1024-d vector of the cover image (CLIP RN50) |

### Important properties of the data

* **Five rows per impression, one click.** Every impression contains five candidate videos and one of them is clicked.
  The click rate is therefore 20% in the training and validation sets. The model scores every row on its own and does not use this structure.
* **New users.** All users in the validation and test sets are absent from the training set. The model cannot
  learn a user ID. It must understand users from their history.
* **Very good item coverage.** Only 0.07% of the test rows contain a video that never appears in the training set.
* **Short histories.** Most histories are short. The notebook prints the mean and the maximum length (Cell 3).

---

## 3. Architecture

![Architecture](doc/model_architecture.png)

The solution is a **cascade** of two independent models. Stage 1 is trained first. Its embeddings are then
frozen and used as an input of Stage 2.

### Stage 1: Item embedding model (Task 1)

**Goal:** give videos that are watched one after the other similar vectors.

* **Inputs per video:** BERT title vector, CLIP cover vector, five tag ids and (optionally) the video ID.
* **Item tower:** each input has its own small branch (BERT to 256, CLIP to 256, tags to 64, item ID to 64). The branches are concatenated and passed through an MLP.
  The output is a 128-d vector with unit length. The ID embedding is hidden at random during training (ID dropout 0.3),
  so that videos without a useful ID are still handled well from their content.
* **User tower (training only):** a causal Transformer in the style of SASRec reads a user's sequence of
  video vectors and predicts the vector of the next video.
* **Loss:** next-item **sampled softmax**. The other videos in the batch are the negatives. A **logQ correction**
  removes the bias towards popular videos. A symmetric InfoNCE loss (weight `ALIGN_W`) aligns the BERT branch and the CLIP branch of the same video.
* **Training data:** one sequence per user, taken from the longest history, with at least 3 videos. This avoids repeated pairs.
* **Output:** only the item tower is kept. Its 128-d vectors are saved to `emb_base.npy` (and to `item_info_new.parquet` when the item table has a 128-d column) and **frozen**.
  The user tower is discarded.

### Stage 2: CTR model (Task 2)

**Goal:** predict the click probability of one candidate video for one user.

1. **Projection.** The frozen 128-d embedding is z-scored when it is loaded, then reduced to 64-d by a learned linear layer.
2. **Shared item representation.** The same function `R(i)` builds the vector of a video, whether it is the target or a history item.
   It combines the projected embedding (64-d), a learned item ID embedding (32-d), the tags (16-d), the popularity levels (4-d + 4-d) and the k-means cluster id (16-d).
   These parts are concatenated and mapped to a 128-d vector by Linear and LayerNorm.
3. **History encoder.** The last 30 history videos are encoded by a 2-layer Transformer with position embeddings and a padding mask.
4. **Target versus history.** The candidate is compared with the history in three ways:
   * **target attention:** multi-head attention with the candidate as the query and the encoded history as keys and values,
   * **mean features:** the mean of the history outputs and its element-wise product with the candidate,
   * **eight cosine similarities:** five in the frozen space (maximum, mean, top-3, last item, recency-weighted) and three in the learned space (maximum, mean, last item).
   The history length (divided by 30) is added as one more feature.
5. **Prediction head.** All features (521 values) are concatenated and normalised with LayerNorm. A DCN-v2 cross network (3 layers) follows,
   then an MLP (256, 128, 1) that outputs one logit.

### Seeds and final score

Cell 8 trains one Stage 2 model for each seed in `SEEDS`. For every seed, the weights of the best validation epoch are kept.
The final score of a test row is the average of the predicted probabilities of all seeds.

### Output

The final file `prediction.csv` has two columns, `ID` and `Task1&2`, with one row per test row in the original order.
It is stored at the root of `prediction.zip`.

---

## 4. Hyperparameters

All values are the defaults of Cell 1 of the notebook.

### Stage 1: Item embedding model

| Parameter | Value |
|---|---|
| Embedding size | 128 |
| Branches (output size) | BERT 256, CLIP 256, tags 64, item ID 64 |
| Fusion MLP | 640 to 256 to 128 (576 to 256 to 128 without the ID branch) |
| User tower | 2 pre-norm Transformer layers, 2 heads, model size 128, feed-forward 256, dropout 0.1 |
| Sequence length | 50 history items (49 inputs, 49 targets) |
| ID dropout | 0.3 |
| Temperature | 0.1 |
| Alignment loss | Symmetric InfoNCE, weight 0.1, temperature 0.07 |
| Negatives | All other videos in the batch, with logQ correction |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | 1e-3, one-cycle schedule (5% warm-up) |
| Batch size | 128 sequences |
| Training steps | 20,000 |
| Gradient clipping | 5.0 |
| Input preprocessing | BERT and CLIP vectors are standardised per dimension |

### Stage 2: CTR model

| Parameter | Value |
|---|---|
| Item representation size | 128 |
| Item ID / tag / likes level / views level / cluster embeddings | 32 / 16 / 4 / 4 / 16 |
| Projected frozen embedding | 64 |
| Number of clusters (k-means) | 256 |
| History length | 30 most recent videos |
| History Transformer | 2 layers, 4 heads, feed-forward 256, dropout 0.1 |
| Target attention | 4 heads |
| Cross network | DCN-v2, 3 layers |
| Prediction head | MLP 521 to 256 to 128 to 1, dropout 0.1 |
| Loss | Binary cross-entropy |
| Optimizer | AdamW, weight decay 1e-5 |
| Learning rate | 2e-3, one-cycle schedule (5% warm-up) |
| Batch size | 4,096 rows |
| Epochs | 12 at most, early stopping with patience 3 |
| Seeds | 2025, 2026, 2027 |

Common settings: gradient clipping 5.0, mixed precision (fp16) on GPU.

---

## 5. Results

All numbers are **AUC on the validation set**. The notebook prints them at the end of Cell 8: the best AUC of
every seed, and the AUC of the average of all seeds.

| Model | Valid AUC |
|---|---:|
| Seed 2025 | 0.7970 |
| Seed 2026 | 0.7975 |
| Seed 2027 | 0.7971 |
| **Average of the seeds (final model)** | 0.8052 |

### How the validation AUC is used

* The validation AUC selects the best epoch of every seed and decides when a run stops.
* No test labels are used. The score on the test set can be a little different from the validation score.
* To measure the effect of one component, change one switch of Cell 1 (for example `USE_DCN = False`), run again and compare the validation AUC.

---

## 6. Reproducibility

### Project structure

```
.
├── README.md                    # this file
├── doc/
│   └── model_architecture.png   # architecture diagram
└── mmctr-cascade.ipynb          # full pipeline: data, Stage 1, Stage 2, submission
```

### How to run

1. Open the notebook on Kaggle with a **GPU** (T4 or P100) and **Internet** enabled.
   Without Internet, attach the dataset as a Kaggle input: it is detected automatically.
2. Check the settings in Cell 1.
3. Run all the cells in order. The notebook downloads the dataset (ModelScope `reczoo/MicroLens_1M_x2`),
   trains Stage 1, freezes the embeddings, trains one Stage 2 model for each seed and writes the submission ZIP
   (`prediction.csv` at the root of the archive).
4. To shorten the run, reduce `STEPS1` or the number of seeds in `SEEDS`.

Every random seed is set from `SEEDS`. The run time grows with `STEPS1`, `EPOCHS2` and the number of seeds.

### Files written by the notebook

| File | Content |
|---|---|
| `emb_base.npy` | Stage 1 embeddings, 128-d, row 0 is the padding item |
| `item_info_new.parquet` | Item table with the new embeddings (only if the item table has a 128-d column) |
| `prediction.csv` | Final scores, columns `ID,Task1&2` |
| `prediction.zip` | Submission file (`prediction.csv` at the root) |

---

## 7. References

* Ni et al. *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), 2023.
* Kang and McAuley. *Self-Attentive Sequential Recommendation* (SASRec), ICDM 2018.
* Yi et al. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019.
* Chen et al. *Behavior Sequence Transformer for E-commerce Recommendation in Alibaba* (BST), 2019.
* Wang et al. *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*, WWW 2021.
* Vaswani et al. *Attention Is All You Need*, NeurIPS 2017.
* Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, 2019.
* Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021.
