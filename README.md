# Multimodal CTR Prediction on MicroLens-1M

A two-stage solution for the **Multimodal CTR Prediction Challenge** (WWW 2025 EReL@MIR Workshop).
Stage 1 learns a 128-dimensional embedding for every video. Stage 2 uses these embeddings to predict
whether a user will click a video.

| | |
|---|---|
| **Challenge tasks covered** | Task 1 (item embeddings), Task 2 (CTR model), Task 1&2 (both together) |
| **Metric** | AUC |
| **Best validation AUC** | **0.8390** (pointwise score) and **0.8416** (score normalised inside each impression) |
| **Framework** | PyTorch, trained on one NVIDIA T4 GPU |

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
3. Measure the contribution of each stage separately, so that Task 1 and Task 2 can also be judged on their own.

### Challenge rules followed

* Only the data of the challenge is used (no external data).
* Only open-source models and the features provided in the dataset are used.
* The embedding model is **not** trained end-to-end with the CTR model. It is trained first and then frozen.
* The CTR model is a **single neural network** (no ensemble, no tree models).

---

## 2. Dataset

The project uses **MicroLens-1M (x2 split)**, a content-driven micro-video recommendation dataset.

### Size

| Split | Rows | Impressions (5 rows each) |
|---|---:|---:|
| Train | 6,155,540 | 1,231,108 |
| Validation | 340,220 | 68,044 |
| Test (no labels) | 343,025 | 68,605 |

| Item statistics | Value |
|---|---:|
| Number of videos (items) | 91,718 |
| Tag vocabulary | 11,740 |
| Tags per video | 5 |
| Users in the embedding training data | 900,000 |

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
| CLIP image vector | 1024-d vector of the cover image |

### Important properties of the data

* **Five rows per impression, one click.** Every impression contains exactly five candidate videos and exactly
  one of them is clicked. The click rate is therefore 20% in the training and validation sets.
* **New users.** All users in the validation and test sets are absent from the training set. The model cannot
  learn a user ID. It must understand users from their history.
* **Very good item coverage.** Only 0.07% of the test rows contain a video that never appears in the training set.
* **Short histories.** The median history in the embedding training data has 6 videos, and the maximum is 50.

---

## 3. Architecture

![Architecture](doc/model_architecture.png)

The solution is a **cascade** of two independent models.

### Stage 1: Item embedding model (Task 1)

**Goal:** give videos that are watched one after the other similar vectors.

* **Inputs per video:** BERT title vector, CLIP cover vector, five tag ids and the video ID.
* **Item tower:** each input has its own small branch. The four branches are concatenated and passed through an MLP.
  The output is a 128-d vector with unit length. During training, the ID branch is randomly switched off
  (id-dropout), so that videos without a useful ID are still handled well from their content.
* **User tower (training only):** a causal Transformer in the style of SASRec reads a user's sequence of
  video vectors and predicts the vector of the next video.
* **Loss:** next-item **sampled softmax**. The other videos in the batch are the negatives. A **logQ correction**
  removes the bias towards popular videos.
* **Training data:** one sequence per user, taken from the longest history. This avoids repeated pairs.
* **Output:** only the item tower is kept. Its 128-d vectors are saved to a file and **frozen**. The user tower is discarded.

### Stage 2: CTR model (Task 2)

**Goal:** predict the click probability of one candidate video for one user.

1. **Projection.** The frozen 128-d embedding is reduced to 64-d by a learned layer.
2. **Shared item representation.** The same function builds the vector of a video, whether it is the target or a history item.
   It combines the projected embedding, a learned item ID embedding (32-d), the tags (16-d) and the popularity levels (4-d + 4-d).
3. **History encoder.** The last 30 history videos are encoded by a 2-layer Transformer with position embeddings and padding mask.
4. **Target versus history.** The candidate is compared with the history in four ways:
   * mean and element-wise product of the history summary,
   * multi-head attention with the candidate as the query,
   * cosine similarities (maximum, mean, top-3, last item and recency-weighted) in the frozen and in the learned space,
   * group context, described below.
5. **Prediction head.** All features are concatenated, normalised with LayerNorm and passed through an MLP (256 → 128 → 1) that outputs one logit.

### Impression-level modeling

Each impression contains five candidates and exactly one click. The CTR model uses this in three places:

* **Group context.** The five candidates of an impression exchange information through a small set-attention layer.
  The layer does not depend on the order of the candidates.
* **Training loss.** A softmax over the five candidates (listwise loss) is mixed with the standard binary cross-entropy.
* **Score normalisation.** At inference, the logits of the five candidates can be normalised with a softmax.

Both the **pointwise score** (sigmoid of the logit) and the **group-normalised score** are evaluated and reported in Section 5.

### Output

The final file `prediction.csv` has two columns, `ID` and `Task1&2`, with one row per test row in the original order.

---

## 4. Hyperparameters

### Stage 1: Item embedding model

| Parameter | Value |
|---|---|
| Embedding size | 128 |
| Branches (output size) | BERT 256, CLIP 256, tags 64 (tag embedding 32), item ID 64 |
| Fusion MLP | 640 → 256 → 128, dropout 0.1 |
| User tower | 2 Transformer layers, 4 heads, model size 128, feed-forward 256, dropout 0.1 |
| Maximum sequence length | 51 (50 history items and the next item) |
| ID-dropout | 0.3 |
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

| Parameter | Value |
|---|---|
| Item representation size | 64 |
| Item ID / tag / likes level / views level embeddings | 32 / 16 / 4 / 4 |
| History length | 30 most recent videos |
| History Transformer | 2 layers, 4 heads, feed-forward 128, dropout 0.1 |
| Target attention | 4 heads, dropout 0.1 |
| Group context | Set attention, 4 heads, size 128 |
| Prediction head | MLP 256 → 128 → 1, dropout 0.2 |
| Trainable parameters | 3,492,203 |
| Loss | 0.7 × softmax over 5 candidates + 0.3 × binary cross-entropy |
| Optimizer | AdamW, weight decay 1e-5 (no decay on embeddings and normalisation layers) |
| Learning rate | 1e-3, cosine decay with linear warm-up (up to 300 steps) |
| Batch size | 820 impressions (4,100 rows) |
| Epochs | 10, the best epoch is selected on the validation set |
| Gradient clipping | 5.0 |
| Precision | Mixed precision (fp16) for training, fp32 for inference |
| Random seed | 0 |

### Baseline CTR model (used to measure the embeddings alone)

| Parameter | Value |
|---|---|
| Inputs | Item ID, tags, levels, projected target, mean of the projected history |
| Network | MLP 256 → 128 → 1, dropout 0.2 |
| Trainable parameters | 3,211,545 |
| Optimizer | Adam, learning rate 1e-3, multiplied by 0.8 after every epoch |
| Loss | Binary cross-entropy |
| Epochs | 7 |

### Training time (one T4 GPU)

| Part | Time |
|---|---|
| Stage 1 | about 2 minutes per epoch (16 minutes in total) |
| Baseline CTR model | about 165 seconds per epoch |
| CTR model of Stage 2 | about 218 seconds per epoch |

---

## 5. Results

All numbers are **AUC on the validation set**.

### Main results

| Setting | Item embeddings | CTR model | AUC |
|---|---|---|---:|
| Reference | Official embeddings | Baseline CTR | 0.7298 |
| **Task 1** (embeddings only) | Stage 1 embeddings | Baseline CTR | **0.7779** |
| **Task 1&2** (pointwise score) | Stage 1 embeddings | Stage 2 CTR model | **0.8390** |
| **Task 1&2** (group-normalised score) | Stage 1 embeddings | Stage 2 CTR model | **0.8416** |

* **Task 1:** with the same baseline CTR model, the learned embeddings improve the AUC from 0.7298 to 0.7779 (+0.0481).
* **Task 1&2:** adding the Stage 2 CTR model improves the AUC by a further +0.0611 (pointwise) and +0.0637 (group-normalised).

### Stage 1 check on unseen users

The embeddings are also tested directly on 5,000 users who were not used for training.
For every position in their history, the model ranks the true next video among all 91,718 videos.

| Metric | Embedding model | Most popular videos |
|---|---:|---:|
| Hit rate @ 10 | 0.049 | 0.001 |
| Mean reciprocal rank | 0.022 | not applicable |

The embedding model finds the true next video in the top 10 **far more often** than a simple popularity ranking.

### Training curves

| Epoch | Baseline CTR (Task 1) | CTR model: pointwise AUC | CTR model: group-normalised AUC |
|---:|---:|---:|---:|
| 1 | 0.7469 | 0.7956 | 0.7990 |
| 2 | 0.7643 | 0.8189 | 0.8224 |
| 3 | 0.7705 | 0.8278 | 0.8315 |
| 4 | 0.7742 | 0.8336 | 0.8359 |
| 5 | 0.7757 | 0.8366 | 0.8389 |
| 6 | 0.7773 | 0.8376 | 0.8403 |
| 7 | 0.7779 | 0.8383 | 0.8411 |
| 8 | – | **0.8390** | **0.8416** |
| 9 | – | 0.8390 | 0.8415 |
| 10 | – | 0.8389 | 0.8415 |

The validation AUC stops improving after epoch 8, so epoch 8 is used for the final predictions.

### Notes

* The baseline CTR model is a simple network written for this project. Its absolute numbers are not the numbers
  of the official evaluation server.
* The group-normalised score uses the fact that each impression has exactly five candidates and one click.
  The pointwise score does not use this fact at inference time, but the model that produces it was trained with
  the impression-level loss and group context described in Section 3.
* Validation AUC was used to choose the epoch. No test labels were used.

---

## 6. Reproducibility

### Project structure

```
.
├── README.md                  # this file
├── doc/
│   └── architecture.png       # architecture diagram
└── mmctr_cascade.ipynb        # full pipeline: data, Stage 1, Stage 2, submission
```

### How to run

1. Open the notebook on Kaggle with a **GPU T4** and **Internet** enabled.
2. Run the cells **in order, one time**. The notebook downloads the dataset automatically.
3. The notebook trains Stage 1, freezes the embeddings, trains Stage 2 and writes the submission ZIP
   (`prediction.csv` at the root of the archive).

All random seeds are fixed to 0.

---

## 7. References

* Ni et al. *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), 2023.
* Kang and McAuley. *Self-Attentive Sequential Recommendation* (SASRec), ICDM 2018.
* Yi et al. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019.
* Vaswani et al. *Attention Is All You Need*, NeurIPS 2017.
* Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, 2019.
* Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021.
