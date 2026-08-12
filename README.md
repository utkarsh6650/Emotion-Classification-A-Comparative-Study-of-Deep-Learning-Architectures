<<<<<<< HEAD
# Emotion-Classification-A-Comparative-Study-of-Deep-Learning-Architectures
Comparative benchmark of RNN, LSTM, GRU, and Bidirectional architectures for text emotion classification on the DAIR-AI Emotion dataset
=======
# Emotion Classification: A Comparative Study of Deep Learning Architectures

A systematic empirical comparison of five recurrent deep learning architectures — **RNN, LSTM, BiLSTM, GRU, and BiGRU** — for multi-class text-based emotion classification on the [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) dataset.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.x-orange">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Methodology](#methodology)
- [Model Architectures](#model-architectures)
- [Results](#results)
- [Confusion Matrices](#confusion-matrices)
- [Discussion & Key Findings](#discussion--key-findings)
- [Sample Predictions](#sample-predictions)
- [Project Structure](#project-structure)
- [Limitations & Future Work](#limitations--future-work)
- [License](#license)

---

## Overview

Understanding emotions from text is an important task in affective computing, with applications in mental-health monitoring, customer feedback, and conversational AI.

In this project, we compare different **recurrent neural network (RNN) models** for six-class emotion classification. All models use the **same preprocessing, training, and evaluation settings** to make the comparison fair.

The dataset mainly contains **short, informal, single-sentence texts**. Because the texts are short, the models do not need to capture very long-range information. This is an important factor when comparing unidirectional and bidirectional models.

### Research Questions

1. Do LSTM and GRU perform better than a basic RNN?
2. Do BiLSTM and BiGRU provide an advantage over their unidirectional versions?
3. Which model works best for **short text** while maintaining a good balance between accuracy and complexity?

**TL;DR:** LSTM and GRU perform much better than the basic RNN, with **GRU achieving the best overall test performance**. Since the texts in this dataset are short, bidirectional models did not provide much additional benefit. In datasets with **longer and more complex texts**, bidirectional models may have a greater advantage because they can use information from both directions of the sequence.

---

## Dataset

- **Source:** [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) (Hugging Face `datasets`)
- **Task:** Single-label, 6-class emotion classification of short English text (e.g., tweets/diary-style sentences)
- **Classes:** `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`
- **Splits (used as provided, no re-shuffling):**

| Split | # Samples |
|---|---|
| Train | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |

- **Class balance:** `joy` and `sadness` dominate the dataset, while `love` and `surprise` are minority classes — this imbalance persists across all three splits and directly motivates the use of **class weighting** during training (see [Methodology](#methodology)).
- **Text length:** Most sentences are short — the modal character length is ~75 characters and the modal word count is ~12 words.

---

## Exploratory Data Analysis

| Class Distribution | Text Length Distribution |
|---|---|
| ![Class distribution](images/class_distribution.png) | ![Text length distribution](images/text_length_distribution.png) |

**Observations:**
- Class distribution is nearly identical across train and test splits, so the test set is a fair  for generalization.
- `joy` and `sadness` together account for the majority of samples; `surprise` is the smallest class by a wide margin.

---

## Methodology

| Stage | Detail |
|---|---|
| **Tokenization** | Keras `Tokenizer`, vocabulary capped at `max_words = 10,000`, `<OOV>` token for unseen words. Fit **only** on the training split to avoid data leakage into validation/test. |
| **Sequence encoding** | `pad_sequences` with `maxlen = 50`, `padding='post'`, `truncating='post'` |
| **Embedding** | Learned embedding layer, `output_dim = 128`, trained end-to-end (no pretrained embeddings) |
| **Class imbalance handling** | `sklearn.utils.class_weight.compute_class_weight(class_weight="balanced")` applied during `.fit()` for every model |
| **Optimizer** | Adam, `learning_rate = 1e-3`, `clipnorm = 1.0` (gradient clipping for training stability) |
| **Loss function** | Sparse categorical cross-entropy |
| **Regularization** | `Dropout(0.5)` after each recurrent block |
| **Early stopping** | Monitors `val_loss`, `patience = 5`, restores best weights |
| **Epochs / Batch size** | Up to 20 epochs (early-stopped in practice), batch size 32 (64 for RNN) |
| **Evaluation protocol** | Each model is evaluated **exactly once** on the held-out test set, after training/early-stopping is complete — the test set is never used for model selection or tuning, only the validation set is. |

All five models share the same embedding dimension, dropout rate, optimizer configuration, and training protocol; the **only variable is the recurrent layer type**.

---

## Model Architectures

All models follow the same two-layer stacked recurrent design:

```
Embedding(vocab=10000, dim=128, input_length=50)
   → Recurrent layer 1 (128 units, return_sequences=True)
   → Dropout(0.5)
   → Recurrent layer 2 (64 units)
   → Dropout(0.5)
   → Dense(6, activation='softmax')
```

| # | Architecture | Recurrent Layer                                        |
| - | ------------ | ------------------------------------------------------ |
| 1 | **RNN**      | `SimpleRNN(128)` → `SimpleRNN(64)`                     |
| 2 | **LSTM**     | `LSTM(128)` → `LSTM(64)`                               |
| 3 | **BiLSTM**   | `Bidirectional(LSTM(128))` → `Bidirectional(LSTM(64))` |
| 4 | **GRU**      | `GRU(128)` → `GRU(64)`                                 |
| 5 | **BiGRU**    | `Bidirectional(GRU(128))` → `Bidirectional(GRU(64))`   |


---

## Results

Final test-set metrics for all five architectures, sorted by test accuracy:

| Model | Test Accuracy | Test Loss | Precision (Weighted) | Recall (Weighted) | F1 (Weighted) | F1 (Macro) |
|---|---|---|---|---|---|---|
| 🥇 **GRU** | **0.9200** | **0.2269** | 0.9303 | 0.9200 | **0.9222** | **0.8834** |
| 🥈 **LSTM** | 0.9165 | 0.2418 | 0.9252 | 0.9165 | 0.9183 | 0.8752 |
| 🥉 **BiLSTM** | 0.9095 | 0.2622 | 0.9163 | 0.9095 | 0.9116 | 0.8615 |
| **BiGRU** | 0.8930 | 0.3218 | 0.9088 | 0.8930 | 0.8962 | 0.8598 |
| **RNN** | 0.2100 | 1.7550 | 0.3343 | 0.2100 | 0.2056 | 0.1754 |



### Per-class F1-score (test set)

| Class | RNN | LSTM | BiLSTM | GRU | BiGRU |
|---|---|---|---|---|---|
| sadness | 0.266 | 0.953 | 0.954 | **0.963** | 0.918 |
| joy | 0.192 | **0.942** | 0.935 | 0.937 | 0.916 |
| love | 0.152 | 0.842 | 0.800 | **0.832** | 0.816 |
| anger | 0.280 | 0.922 | 0.922 | **0.928** | 0.911 |
| fear | 0.071 | 0.861 | 0.857 | **0.876** | 0.868 |
| surprise | 0.091 | 0.732 | 0.701 | **0.767** | 0.731 |

> The minority classes (love and surprise) have the lowest F1 scores in all architectures because there are fewer training examples for these classes. Class weighting helps somewhat, but does not fully solve the imbalance.

---

## Confusion Matrices

<table>
<tr>
<td><b>RNN (baseline)</b><br><img src="images/confusion_matrix_rnn.png" width="420"></td>
<td><b>LSTM</b><br><img src="images/confusion_matrix_lstm.png" width="420"></td>
</tr>
<tr>
<td><b>BiLSTM</b><br><img src="images/confusion_matrix_bilstm.png" width="420"></td>
<td><b>GRU (best model)</b><br><img src="images/confusion_matrix_gru.png" width="420"></td>
</tr>
<tr>
<td><b>BiGRU</b><br><img src="images/confusion_matrix_bigru.png" width="420"></td>
<td></td>
</tr>
</table>

All confusion matrix images are available in [`images/`](images/).

---

## Key Findings

1. **Gated models (LSTM, GRU) crushed the plain RNN.** Adding gates to remember important words boosted accuracy from 21% to over 90%. The plain RNN basically couldn't learn the task at all, while every gated model did well — this was by far the biggest factor in performance, much bigger than any other design choice.

2. **GRU was the best model overall, slightly ahead of LSTM.** GRU is a simpler, lighter version of LSTM, and here it not only matched LSTM but edged past it — showing that the extra complexity in LSTM wasn't needed for this dataset of short sentences.

3. **Reading text backward as well as forward (BiLSTM/BiGRU) didn't help.** Both bidirectional models performed a bit worse than their simpler one-directional versions. Since the sentences here are short, there wasn't much extra information to gain from reading them in both directions — it just made the models a little more complicated without any real benefit.

---

## Sample Predictions

Qualitative predictions from the best-performing model (GRU) on unseen, hand-written sentences:

| Text | Predicted Emotion |
|---|---|
| "I can't believe how happy I am right now, this is amazing!" | surprise |
| "I feel so alone and hopeless today." | sadness |
| "I am furious that they cancelled the trip at the last minute." | anger |
| "I feel terrified when walking down dark alleyways alone." | fear |
| "I was shocked and completely surprised by the unexpected gift!" | surprise |

> Note: the first example is arguably ambiguous between `joy` and `surprise` given the exclamatory phrasing — a good illustration of why `surprise` is the hardest class to disambiguate even for a well-trained model.

---

## Project Structure

```
Emotion-Classification-A-Comparative-Study-of-Deep-Learning-Architectures/
├── README.md
├── requirements.txt
├── notebooks/
│   └── emotion_classification.ipynb    
├── images/
│   ├── class_distribution.png
│   ├── text_length_distribution.png
│   ├── confusion_matrix_rnn.png
│   ├── confusion_matrix_lstm.png
│   ├── confusion_matrix_bilstm.png
│   ├── confusion_matrix_gru.png
│   └── confusion_matrix_bigru.png
                  
```

---

---

## Limitations & Future Work

- **No pretrained embeddings** (e.g., GloVe, Word2Vec) or transformer-based encoders (e.g., BERT/RoBERTa) were used — a natural next step to raise the accuracy ceiling further, especially on minority classes.
- **Single run per architecture** — results are not averaged over multiple seeds, so reported numbers carry some run-to-run variance, particularly for the smaller `love`/`surprise` classes.
- **Fixed hyperparameters across models** — this was a deliberate choice for a controlled architectural comparison, but per-model hyperparameter tuning (learning rate, hidden size, dropout) could shift the ranking, especially for BiLSTM/BiGRU.
- **Class imbalance** is only partially addressed via class weighting; oversampling minority classes (e.g., SMOTE-for-text, back-translation augmentation) is a promising direction.
- **Future extensions:** transformer fine-tuning baseline (e.g., DistilBERT), attention-layer visualization, and error analysis specifically on the `love`/`surprise` confusion pairs.

---



## License

This project is licensed under the [MIT License](LICENSE).

>>>>>>> master
