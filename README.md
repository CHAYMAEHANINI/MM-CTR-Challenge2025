# Multimodal CTR Prediction on MicroLens-1M

A two-stage solution for the **Multimodal CTR Prediction Challenge** (WWW 2025 EReL@MIR Workshop).
Stage 1 learns a 128-dimensional embedding for every video. Stage 2 uses these embeddings to predict
whether a user will click a video.

| | |
|---|---|
| **Challenge tasks covered** | Task 1 (item embeddings), Task 2 (CTR model), Task 1&2 (both together) |
| **Metric** | AUC |
| **Submitted model** | `r1`, profile `strict` (no group structure, no item ID in Stage 1) |
| **Validation AUC of the submitted model** | **0.7994** (pointwise score), saved in the notebook outputs |
| **Reference result, `extended` profile** | 0.8390 (pointwise) and 0.8416 (group-normalised), from an earlier run (see [Section 5](#5-results)) |
| **Framework** | PyTorch, trained on one NVIDIA T4 GPU (Kaggle) |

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
3. Measure the contribution of each part with a ladder of experiments, where every change is tested alone.

### Challenge rules followed

* Only the data of the challenge is used (no external data).
* Only open-source models and the features provided in the dataset are used.
* The embedding model is **not** trained end-to-end with the CTR model. It is trained first and then frozen.
* The CTR model is a **single neural network** (no ensemble, no tree models). One run gives one set of predictions.

### Two configuration profiles

The rules say nothing about two points: using the structure of the test set (every impression has 5 rows and
1 click), and giving the item ID to the Stage 1 model. One switch, `PROFILE`, controls both.

| `PROFILE` | Item ID in Stage 1 | Group context in Stage 2 | Listwise loss | Group-normalised file |
|---|---|---|---|---|
| **`strict`** (default, submitted) | off | off | off | not written |
| `extended` | on | on | 0.7 | written |

The `strict` profile avoids both open points, so it is the safe choice. The `extended` profile gives a higher
validation AUC and is reported separately in Section 5.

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
| Users in the embedding training data | 900,000 (895,000 for training, 5,000 held out for checking) |

### Fields

| Field | Description |
|---|---|
| `user_id`, `timestamp` | The user and the time of the impression |
| `item_id` | The candidate video |
| `hist_seq` | The last 50 videos in the user's history before this impression (oldest first, zero padded) |
| `likes_level`, `views_level` | Popularity level of the candidate video (11 levels each) |
| `label` | 1 if the user clicked the candidate, otherwise 0 |
| `item_tags` | Five tag ids for each video |
| `item_emb_d128` | The official 128-d item embedding (used as a reference) |
| BERT text vector | 768-d vector of the video title |
| CLIP image vector | 1024-d vector of the cover image (CLIP RN50) |

### Important properties of the data

* **Five rows per impression, one click.** Every impression contains exactly five candidate videos and exactly
  one of them is clicked. The click rate is therefore 20% in the training and validation sets. The notebook checks this
  with assertions. In the training file, the clicked row is always the first row of its impression, so the models never
  use the row position (the group context is order-independent).
* **New users.** All users in the validation and test sets are absent from the training set. The model cannot
  learn a user ID. It must understand users from their history.
* **Very good item coverage.** Only 0.07% of the test rows contain a video that never appears in the training set.
* **Short histories.** The median history in the embedding training data has 6 videos, and the maximum is 50.

---

## 3. Architecture

![Architecture](doc/model_architecture.png)

The solution is a **cascade** of two independent models. In the figure, solid boxes are the submitted model
(`strict` profile, experiment `r1`). Dashed boxes marked with `*` are optional switches that are off in the submitted
run. They are used by the `extended` profile or by the other experiments of the ladder (Section 5).

### Stage 1: Item embedding model (Task 1)

**Goal:** give videos that are watched one after the other similar vectors.

* **Inputs per video:** BERT title vector, CLIP cover vector and five tag ids. The video ID is an optional input (`extended` profile).
* **Item tower:** each input has its own small branch (BERT to 256, CLIP to 256, tags to 64). The branches are concatenated and passed through an MLP.
  The output is a 128-d vector with unit length. If the ID branch is on, it is randomly switched off during training
  (id-dropout 0.3), so that videos without a useful ID are still handled well from their content.
* **User tower (training only):** a causal Transformer in the style of SASRec reads a user's sequence of
  video vectors and predicts the vector of the next video.
* **Loss:** next-item **sampled softmax**. The other videos in the batch are the negatives. A **logQ correction**
  removes the bias towards popular videos.
* **Training data:** one sequence per user, taken from the longest history (the last impression). This avoids repeated pairs.
* **Output:** only the item tower is kept. Its 128-d vectors are saved to a file (`emb_base.npy`, `item_info_base.parquet`, same format as the official file) and **frozen**.
  The user tower is discarded.
* **Optional (experiment `r4`):** a symmetric InfoNCE loss that aligns the BERT branch and the CLIP branch of the same video.

### Stage 2: CTR model (Task 2)

**Goal:** predict the click probability of one candidate video for one user.

1. **Projection.** The frozen 128-d embedding is reduced to 64-d by a learned layer (Linear, LayerNorm).
2. **Shared item representation.** The same function `R(i)` builds the vector of a video, whether it is the target or a history item.
   It combines the projected embedding (64-d), a learned item ID embedding (32-d), the tags (16-d) and the popularity levels (4-d + 4-d).
   An optional cluster embedding (16-d, k-means on the frozen table) is used by experiments `r2` and later.
3. **History encoder.** The last 30 history videos are encoded by a 2-layer Transformer with position embeddings and a padding mask.
4. **Target versus history.** The candidate is compared with the history in three ways:
   * **target attention:** multi-head attention with the candidate as the query and the encoded history as keys and values,
   * **mean features:** the mean of the history outputs and its element-wise product with the candidate,
   * **eight cosine similarities:** five in the frozen space (maximum, mean, top-3, last item, recency-weighted) and three in the learned space (maximum, mean, last item).
   The history length (divided by 30) is added as one more feature.
5. **Prediction head.** All features (265 values) are concatenated, normalised with LayerNorm and passed through an MLP (256, 128, 1) that outputs one logit.

Optional modules, all off in the submitted run: target token instead of target attention (`r3`), DCNv2 or gated head (`r3dcn`, `r3gate`),
time-gap embedding (`USE_TIME`), and the group context described below.

### Impression-level modeling (`extended` profile only)

Each impression contains five candidates and exactly one click. The `extended` profile uses this in three places:

* **Group context.** The five candidates of an impression exchange information through a small set-attention layer (4 heads, size 128).
  The layer does not depend on the order of the candidates.
* **Training loss.** A softmax over the five candidates (listwise loss, weight 0.7) is mixed with the binary cross-entropy (weight 0.3).
* **Score normalisation.** At inference, the logits of the five candidates can be normalised with a softmax.

In the `strict` profile the loss is plain binary cross-entropy and the submitted score is the sigmoid of the logit.
The group-normalised AUC is still computed on the validation set as a diagnostic.

### Output

The final file `prediction.csv` has two columns, `ID` and `Task1&2`, with one row per test row in the original order.
It is stored at the root of `submission/prediction_<experiment>_pointwise.zip`.

---

## 4. Hyperparameters

All values are the defaults of the notebook (`PROFILE = "strict"`).

### Stage 1: Item embedding model

| Parameter | Value |
|---|---|
| Embedding size | 128 |
| Branches (output size) | BERT 256, CLIP 256, tags 64 (tag embedding 32); item ID 64 (`extended` only) |
| Fusion MLP | 576 to 256 to 128 (640 to 256 to 128 with the ID branch), dropout 0.1 |
| User tower | 2 pre-norm Transformer layers, 4 heads, model size 128, feed-forward 256, dropout 0.1 |
| Maximum sequence length | 51 (50 history items and the next item) |
| ID-dropout (`extended` only) | 0.3 |
| Temperature | 0.1 |
| Negatives | All other videos in the batch, with logQ correction |
| Optimizer | AdamW, weight decay 1e-5 |
| Learning rate | 1e-3, one-cycle schedule (5% warm-up) |
| Batch size | 512 sequences |
| Epochs | 8 |
| Gradient clipping | 5.0 |
| Held-out users for checking | 5,000 |
| Input preprocessing | BERT and CLIP vectors are standardised per dimension |

### Stage 2: CTR model

| Parameter | `strict` (submitted, `r1`) | `extended` (earlier run) |
|---|---|---|
| Item representation size | 64 | 64 |
| Item ID / tag / likes level / views level embeddings | 32 / 16 / 4 / 4 | 32 / 16 / 4 / 4 |
| History length | 30 most recent videos | 30 most recent videos |
| History Transformer | 2 layers, 4 heads, feed-forward 128, dropout 0.1 | same |
| Target attention | 4 heads, dropout 0.1 | same |
| Group context | none | Set attention, 4 heads, size 128 |
| Prediction head | MLP 256 to 128 to 1, dropout 0.2 | same |
| Trainable parameters | 3,326,315 | 3,492,203 |
| Loss | Binary cross-entropy | 0.7 x softmax over 5 candidates + 0.3 x binary cross-entropy |
| Epoch selection | Pointwise validation AUC | Group-normalised validation AUC |
| Learning rate | 5e-4 | 1e-3 |
| Batch size | 250 impressions (1,250 rows) | 820 impressions (4,100 rows) |
| Epochs | 8, early stopping with patience 2 | 10, the best epoch is selected |
| Time per epoch (T4) | about 266 s | about 218 s |

Common settings: AdamW with weight decay 1e-5 (no decay on embeddings, normalisation layers and biases),
cosine decay with linear warm-up (up to 300 steps), gradient clipping 5.0, mixed precision (fp16) for training and fp32 for inference, random seed 0.

> The `extended` column describes the earlier run that produced 0.8390. The notebook's `PROFILE = "extended"` switches
> the same modules on but keeps the learning rate, batch size and epochs of the table above (5e-4, 250, 8), so it is expected to
> give a similar result, not necessarily the identical one.

### Baseline CTR model (used to measure the embeddings alone)

| Parameter | Value |
|---|---|
| Inputs | Item ID, tags, levels, projected target, mean of the projected history |
| Network | MLP 256 to 128 to 1, dropout 0.2 |
| Trainable parameters | 3,211,545 |
| Optimizer | Adam, learning rate 1e-3, multiplied by 0.8 after every epoch |
| Loss | Binary cross-entropy |
| Epochs | 7 |
| Time per epoch (T4) | about 165 s |

### Stage 1 training time (one T4 GPU)

About 110 seconds per epoch, 15 minutes in total.

---

## 5. Results

All numbers are **AUC on the validation set**. Every run uses seed 0 and a single model.

### Experiment ladder (saved run of the notebook, `strict` profile)

Each change is tested alone, with the same Stage 1 embeddings. A change is kept only if it improves the validation AUC.

| Experiment | Change | Parameters | Pointwise AUC | Group-normalised AUC (diagnostic) |
|---|---|---:|---:|---:|
| **`r1`** | History Transformer + target attention | 3,326,315 | **0.7994** | 0.8334 |
| `r2` | `r1` + cluster embedding | 3,331,451 | 0.7989 | 0.8328 |
| `r3` | `r2` + target token, last-k and max-pool readout | 3,397,435 | 0.7985 | 0.8326 |

Neither the cluster embedding nor the target token improves the AUC, so the automatic selection keeps `r1`
(`FINAL_EXP = "auto"`). The differences between the three runs are below 0.001. This is small enough that
another seed could change their order (only one seed was run, so the seed-to-seed variation was not measured).
The experiments `r3dcn`, `r3gate` and `r4` are implemented but were not run.

The submitted file is `prediction_r1_pointwise.zip` (343,025 rows, 340,614 distinct scores).

### Earlier runs (not part of the saved notebook outputs)

These numbers come from earlier runs. To reproduce the first two, set `EXPERIMENTS = ["reference", "task1"]` (about 20 minutes each).

| Setting | Item embeddings | CTR model | AUC |
|---|---|---|---:|
| Reference | Official embeddings | Baseline CTR | 0.7298 |
| **Task 1** (embeddings only) | Stage 1 embeddings | Baseline CTR | 0.7779 |
| **Task 1&2**, `extended` profile (pointwise) | Stage 1 embeddings | Stage 2 CTR model with group context and listwise loss | 0.8390 |
| **Task 1&2**, `extended` profile (group-normalised) | Stage 1 embeddings | same | 0.8416 |

* **Task 1:** with the same baseline CTR model, the learned embeddings improve the AUC from 0.7298 to 0.7779 (+0.0481).
* **`extended` profile:** the gain of about +0.04 over the `strict` result comes from the group context, the listwise loss and the ID branch.
  These use the 5-rows-1-click structure of the data and an item ID in Task 1, two points that the challenge rules do not mention.
  The number is reported for information. The submitted model does not use them.

### Stage 1 check on unseen users

The embeddings are also tested directly on 5,000 users who were not used for training.
For every position in their history, the model ranks the true next video among all videos of the catalogue.

| Metric (epoch 8) | Embedding model (`strict`) | Most popular videos |
|---|---:|---:|
| Hit rate @ 10 | 0.043 | 0.001 |
| Mean reciprocal rank | 0.019 | not applicable |

The hit rate reaches its maximum of 0.046 at epoch 7. The embedding model finds the true next video in the top 10
about **40 times more often** than a simple popularity ranking.

### Training curves (saved run)

| Epoch | `r1` pointwise | `r1` group-normalised | `r2` pointwise | `r3` pointwise |
|---:|---:|---:|---:|---:|
| 1 | 0.7600 | 0.7906 | 0.7601 | 0.7608 |
| 2 | 0.7813 | 0.8134 | 0.7812 | 0.7814 |
| 3 | 0.7905 | 0.8237 | 0.7901 | 0.7901 |
| 4 | 0.7951 | 0.8287 | 0.7944 | 0.7941 |
| 5 | 0.7976 | 0.8314 | 0.7969 | 0.7965 |
| 6 | 0.7988 | 0.8327 | 0.7984 | 0.7980 |
| 7 | 0.7992 | 0.8332 | 0.7988 | 0.7984 |
| 8 | **0.7994** | **0.8334** | 0.7989 | 0.7985 |

The training loss of `r1` decreases steadily from 0.4476 to 0.3934. The validation AUC gains only +0.0002 in the last epoch, so the model has converged
under the cosine schedule. Early stopping was not triggered.

### Notes

* The baseline CTR model is a simple network written for this project. Its absolute numbers are not the numbers
  of the official evaluation server.
* The group-normalised score uses the fact that each impression has exactly five candidates and one click.
  In the `strict` profile it is computed for diagnosis only and no file is written for it.
* Validation AUC was used to choose the epoch and the experiment. No test labels were used. The score on the test set can be a little lower.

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

1. Open the notebook on Kaggle with a **GPU** (T4 x2, T4 or P100) and **Internet** enabled. The notebook uses the first GPU only.
   Without Internet, attach the dataset as a Kaggle input: it is detected automatically.
2. Quick test: set `DEBUG = True` in Step 1. It uses a small part of the data, runs every code path and also works on CPU.
3. Full run: set `DEBUG = False` and run the cells **in order, one time**. The notebook downloads the dataset (ModelScope `reczoo/MicroLens_1M_x2`),
   trains Stage 1, freezes the embeddings, trains the Stage 2 experiments and writes the submission ZIP
   (`prediction.csv` at the root of the archive).
4. Choose the profile with `PROFILE = "strict"` or `"extended"`, and the runs with `EXPERIMENTS`.

All random seeds are fixed to 0. The full default run (Stage 1, then `r1`, `r2`, `r3`) takes about 2 hours on one T4 (Stage 1: 15 minutes, `r1`, `r2` and `r3`: 36 minutes each).

### Files written by the notebook

| File | Content |
|---|---|
| `emb_<variant>.npy`, `item_info_<variant>.parquet` | Stage 1 embeddings (same format as the official `item_info.parquet`) |
| `best_<experiment>.pt` | Best weights of each Stage 2 experiment |
| `val_logit_<experiment>.npy`, `test_logit_<experiment>.npy` | Validation and test logits of the best epoch |
| `submission/prediction_<experiment>_pointwise.zip` | Submission file (`prediction.csv` inside) |

---

## 7. References

* Ni et al. *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), 2023.
* Kang and McAuley. *Self-Attentive Sequential Recommendation* (SASRec), ICDM 2018.
* Yi et al. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019.
* Chen et al. *Behavior Sequence Transformer for E-commerce Recommendation in Alibaba* (BST), 2019.
* Xia et al. *TransAct: Transformer-based Realtime User Action Model for Recommendation at Pinterest*, KDD 2023.
* Wang et al. *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*, WWW 2021.
* Vaswani et al. *Attention Is All You Need*, NeurIPS 2017.
* Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, 2019.
* Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021.
