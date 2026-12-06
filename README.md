# Multimodal CTR Prediction on MicroLens-1M

A two-stage solution for the **Multimodal CTR Prediction Challenge** (WWW 2025 EReL@MIR Workshop).
Stage 1 (Task 1) learns a 128-dimensional embedding for every video from its title, cover image and tags.
Stage 2 (Task 2) freezes these embeddings and uses them in a CTR model that predicts whether a user clicks a video.

| | |
|---|---|
| **Challenge tasks covered** | Task 1 (item embeddings), Task 2 (CTR model), Task 1&2 (both together, trained separately) |
| **Metric** | AUC |
| **Final model** | Stage 1 multimodal encoder (frozen) + Stage 2 CTR model (history Transformer, DIN target attention, DCN-v2 and MLP head) |
| **Validation AUC** | **0.8491** (seed 42, EMA weights, see [Section 5](#5-results)) |
| **Framework** | PyTorch, trained on one Kaggle GPU |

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

### Tasks

| Task | What must be built | How it is evaluated |
|---|---|---|
| **Task 1: Multimodal item embedding** | A model that turns the content of each video into a 128-d vector | The vectors are plugged into a fixed CTR model, and the AUC is measured |
| **Task 2: Multimodal CTR modeling** | A CTR model that uses the provided item embeddings | AUC on the test set |
| **Task 1&2: Both together** | An embedding model **and** a CTR model, trained separately | AUC on the test set |

### Goal

The goal of this project is the **Task 1&2** setting:

1. Learn item embeddings with a multimodal encoder trained alone with a contrastive loss (Stage 1).
2. Freeze them and build a CTR model that uses them together with the user's history (Stage 2).
3. Report the validation AUC and write the submission files.

### Challenge rules

* Only the data of the challenge is used (no external data).
* Only open-source models and the features provided in the dataset are used (BERT text vectors, CLIP image vectors, tags, popularity levels).
* The two models are **separate**. The embedding model is trained first and then frozen. No gradient flows from the CTR loss back to Stage 1.
* The CTR model is a neural network. No tree models are used.
* `user_id` is not used by the model, because the users of the test set never appear in the training set.

### Configuration switches

All the important settings are in the first code cell (`CFG`) of the notebook:

| Switch | What it does | Default |
|---|---|---|
| `TRAIN_FRAC` | Fraction of the training rows that is used (0.1 for a quick test) | 1.0 |
| `EMB_SOURCE` | `"task1"` uses our Stage 1 embeddings, `"given"` uses the official `item_emb_d128` column, to compare the two | `"task1"` |
| `SEEDS` | One Stage 2 model per seed, predictions are averaged | `[42]` |
| `T1_*` | Stage 1 settings (rows, epochs, batch size, learning rate, temperature) | see [Section 4](#4-hyperparameters) |
| `T2_*`, `EVAL_EVERY`, `PATIENCE` | Stage 2 settings and early stopping | see [Section 4](#4-hyperparameters) |

---

## 2. Dataset

The project uses **MicroLens-1M (x2 split)**, a content-driven micro-video recommendation dataset.
The notebook expects the files to be present as a Kaggle input (the folder `microlens-1m-x2`).

### Size

| Split | Rows |
|---|---:|
| Train | 6,155,540 |
| Validation | 340,220 |
| Test (no labels) | 343,025 |

The click rate is 0.2 in both the training and the validation set.

| Item statistics | Value |
|---|---:|
| Rows in the item table (row 0 is the padding item) | 91,718 |
| Tag vocabulary | 11,740 |
| History length (zero padded) | 50 |

### Files and fields used

| File | Fields used |
|---|---|
| `train.parquet`, `valid.parquet`, `test_unlabeled.parquet` | `item_id` (candidate video), `hist_seq` (the last 50 videos of the user, oldest first, zero padded), `hist_seq_ts` (timestamps of the history), `timestamp`, `label` (train and valid only), `ID` (test only) |
| `item_info.parquet` | `item_id`, `item_tags`, `item_emb_d128` (official embedding, only used if `EMB_SOURCE = "given"`) |
| `item_raw_feature.parquet` | `txt_emb_BERT` (768-d title vector), `img_emb_CLIPRN50` (1024-d cover vector), `likes_level`, `views_level` (popularity levels, 11 values), `item_title` (only used to print neighbours) |

### Important properties of the data

* **New users.** The users of the validation and test sets are absent from the training set. The model cannot
  learn a user ID. It must understand users from their history.
* **Time information.** For each history item, the notebook computes the time gap to the current impression, and the context of the impression (hour, weekday).

---

## 3. Architecture

![Architecture](doc/model_architecture.png)

The solution is a **cascade** of two independent models. Stage 1 is trained first. Its embeddings are then
frozen and used as an input of Stage 2. The diagram is also available as `doc/model_architecture.pdf`
(source: `doc/model_architecture.tex`).

### Stage 1: Multimodal item encoder (Task 1)

**Goal:** give videos that are watched close to each other in a history similar vectors.

* **Inputs per video:** BERT title vector (768-d), CLIP cover vector (1024-d) and the tag ids.
* **Branches:** BERT goes through an MLP (768 to 512 to 128, LayerNorm, GELU), CLIP through an MLP (1024 to 512 to 128),
  and the tags through an `EmbeddingBag` (mean, 128-d). A dropout of 0.1 is applied on the BERT and CLIP inputs during training.
* **Gated fusion:** a linear layer reads the three 128-d vectors and outputs three softmax weights. The three vectors are summed with these weights,
  then an MLP (128 to 256 to 128) and a LayerNorm give the final 128-d embedding.
* **Training pairs:** two kinds of positive pairs are built from 2,000,000 randomly chosen training rows:
  * two neighbouring videos in the history of a row (one random position per row),
  * the last video of the history and the clicked candidate (only for rows with label 1).
  This gives **2,399,950 pairs**.
* **Loss:** symmetric **InfoNCE** with temperature 0.07. The other videos of the batch are the negatives.
  Pairs in which the same video appears twice in the batch are masked out.
* **Output:** the embeddings of all 91,718 items (shape `91718 x 128`). Row 0 is set to zero (padding).
  They are saved as `task1_output/item_info.parquet` (same format as the official item table, with the new `item_emb_d128` column)
  and `task1_output/item_emb_d128.npy`. A sanity check prints the nearest neighbours (by title) of three random videos.

### Stage 2: CTR model (Task 2)

**Goal:** predict the click probability of one candidate video for one user.

1. **Frozen embedding.** The Stage 1 table is z-scored per dimension (row 0 stays zero) and stored as a **buffer**, not as a parameter.
   It is never updated. A learned linear layer (128 to 64, LayerNorm, GELU) projects it.
2. **Shared item representation.** The same function builds the vector of a video, whether it is the target or a history item.
   It concatenates the item ID embedding (64-d), the projected frozen embedding (64-d), the tags (`EmbeddingBag`, 32-d)
   and the likes and views levels (16-d + 16-d). A Linear layer, a LayerNorm and a GELU map this 192-d vector to **128-d**.
3. **History encoder.** The 50 history vectors get a position embedding and a time-gap embedding (the gap to the current impression, in log2 seconds buckets).
   A 2-layer pre-norm Transformer (4 heads, feed-forward 256, dropout 0.1) with a padding mask encodes them.
4. **Target versus history.** The candidate (query `q`) is compared with the encoded history `h` in several ways:
   * **DIN attention:** a small MLP reads `[q, h, q-h, q*h]` (512 to 128 to 64 to 1) and gives one weight per history item. The weighted sum of the history is the DIN vector.
   * **last item** and **mean** of the encoded history,
   * **six similarity features:** cosine similarity between the candidate and the history in the frozen space (maximum, mean, last item),
     tag overlap (maximum and mean), and the filled fraction of the history (length divided by 50).
5. **Context.** Embeddings of the hour (8-d), the weekday (4-d), the time gap since the last item (8-d) and the history length (8-d).
6. **Prediction head.** The features `[q, DIN, last, mean, similarity, context]` form a vector of size
   F = 4 x 128 + 6 + 28 = **546**. It goes through two branches in parallel:
   * a **DCN-v2** cross network with 3 layers (`x_{l+1} = x_0 * (W x_l) + x_l`),
   * an **MLP** (546 to 512 to 256 to 128, LayerNorm, GELU, dropout 0.2).
   The two outputs are concatenated and a linear layer produces one logit. The click probability is its sigmoid.

### Training of Stage 2

* **EMA.** An exponential moving average of the weights (decay 0.999) is evaluated on the validation set. The best EMA weights are kept.
* **Early stopping.** The validation AUC is computed every 750 steps and at the end of every epoch. Training stops after 4 evaluations without improvement.
* **Seeds.** One model is trained for each seed in `SEEDS`. The final logit of a test row is the average over the seeds (with the default `SEEDS = [42]`, this is a single model).

### Output

* `task1_output/item_info.parquet`: the Task 1 submission (item table with the new embeddings).
* `prediction.csv`: columns `ID` and `Task1&2`, one row per test row. It is stored at the root of `prediction.zip`.

---

## 4. Hyperparameters

All values are the defaults of the notebook.

### Stage 1: Multimodal item encoder

| Parameter | Value |
|---|---|
| Embedding size | 128 |
| BERT / CLIP branches | 768 to 512 to 128 / 1024 to 512 to 128 (LayerNorm, GELU) |
| Tag branch | `EmbeddingBag` mean, 128-d, vocabulary 11,740 |
| Fusion | Softmax gate over 3 branches, then MLP 128 to 256 to 128 and LayerNorm |
| Input dropout | 0.1 (BERT and CLIP) |
| Training rows / pairs | 2,000,000 rows / 2,399,950 pairs |
| Loss | Symmetric InfoNCE, temperature 0.07, in-batch negatives |
| Optimizer | AdamW, weight decay 1e-5 |
| Learning rate | 1e-3, one-cycle schedule (5% warm-up) |
| Batch size | 4,096 pairs |
| Epochs | 5 |

### Stage 2: CTR model

| Parameter | Value |
|---|---|
| Item representation size | 128 (from 64 ID + 64 projected embedding + 32 tags + 16 likes + 16 views) |
| History length | 50 |
| History Transformer | 2 layers, 4 heads, feed-forward 256, dropout 0.1, pre-norm, GELU |
| Position / time-gap embeddings | 50 positions / 33 buckets, size 128 |
| DIN attention MLP | 512 to 128 to 64 to 1 |
| Context embeddings | hour 8, weekday 4, gap 8, history length 8 |
| Feature vector size | 546 |
| Cross network | DCN-v2, 3 layers |
| MLP branch | 546 to 512 to 256 to 128, dropout 0.2 |
| Loss | Binary cross-entropy |
| Optimizer | AdamW, weight decay 1e-5 |
| Learning rate | 1e-3, 300 warm-up steps, then cosine decay to 5% |
| Batch size | 4,096 rows |
| Epochs | 8 at most |
| Evaluation / patience | every 750 steps / 4 evaluations |
| EMA decay | 0.999 |
| Seeds | 42 |

Common settings: gradient clipping 5.0 (Stage 2), mixed precision (fp16) on GPU.

---

## 5. Results

All numbers are **AUC on the validation set** (340,220 rows).

| Model | Valid AUC |
|---|---:|
| Seed 42 (best EMA checkpoint, step 9,012, end of epoch 6) | 0.84919 |
| **Final model (average of the seeds = one seed)** | **0.8491** |

### Stage 1

The InfoNCE loss decreases from 7.7455 (epoch 1) to 7.2022 (epoch 5).

| Epoch | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Loss | 7.7455 | 7.4767 | 7.3498 | 7.2533 | 7.2022 |

### Stage 2

Validation AUC (EMA weights) during training:

| Step | 750 | 1,500 | 3,000 | 4,500 | 6,000 | 7,500 | 9,000 | 9,012 (best) | 10,500 | 11,250 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Valid AUC | 0.6759 | 0.7522 | 0.8056 | 0.8300 | 0.8425 | 0.8482 | 0.8492 | **0.8492** | 0.8476 | 0.8466 |

The AUC increases until the end of epoch 6, then decreases slightly. Training stops early in epoch 8 and the best weights are restored.
The run takes about 3,700 seconds on the Kaggle GPU for Stage 2.

### Submission check

The mean predicted probability on the test set is **0.1971**, which is close to the expected click rate of 0.2. The file contains 343,025 rows.

### How the validation AUC is used

* The validation AUC selects the best checkpoint and decides when training stops.
* No test labels are used. The score on the test set can be a little different from the validation score.
* To measure the effect of the Stage 1 embeddings, set `EMB_SOURCE = "given"`, run again and compare the validation AUC.

---

## 6. Reproducibility

### Project structure

```
.
├── README.md                              # this file
├── doc/
│   ├── model_architecture.png             # architecture diagram
│   ├── model_architecture.pdf             # same, vector format
│   └── model_architecture.tex             # LaTeX (TikZ) source of the diagram
└── mmctr-task1-task2-cascade.ipynb        # full pipeline: data, Task 1, Task 2, submission
```

### How to run

1. Open the notebook on Kaggle with a **GPU** and attach the dataset `microlens-1m-x2` as an input.
   The notebook finds `train.parquet` automatically under `/kaggle/input`.
2. Check the settings in the first code cell (`CFG`).
3. Run all the cells in order. The notebook builds the history and time tables, trains Stage 1, writes the Task 1 files,
   trains one Stage 2 model for each seed and writes the submission files.
4. For a quick test, set `TRAIN_FRAC = 0.1`.

Every random seed is set from `SEEDS` (Stage 1 uses the fixed seed 0). The run time grows with `T1_EPOCHS`, `T2_EPOCHS` and the number of seeds.

### Files written by the notebook

| File | Content |
|---|---|
| `task1_output/item_info.parquet` | Item table with the Stage 1 embeddings in `item_emb_d128` (Task 1 submission) |
| `task1_output/item_emb_d128.npy` | Stage 1 embeddings, `91718 x 128`, row 0 is the padding item |
| `prediction.csv` | Final scores, columns `ID,Task1&2` |
| `prediction.zip` | Submission file (`prediction.csv` at the root) |

---

## 7. References

* Ni et al. *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), 2023.
* Zhou et al. *Deep Interest Network for Click-Through Rate Prediction* (DIN), KDD 2018.
* Wang et al. *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*, WWW 2021.
* van den Oord et al. *Representation Learning with Contrastive Predictive Coding* (InfoNCE), 2018.
* Vaswani et al. *Attention Is All You Need*, NeurIPS 2017.
* Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, 2019.
* Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021.
