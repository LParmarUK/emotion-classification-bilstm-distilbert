# Emotion classification: BiLSTM and DistilBERT

CPS6003 Deep Learning, Assessment 1. Six-class emotion classification (sadness, joy, love, anger, fear, surprise) on [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion).

## Notebook

[`notebooks/emotion_classification.ipynb`](notebooks/emotion_classification.ipynb) runs end to end in Google Colab on a T4 GPU:

1. Data loading and data-quality cleaning of the training split (leakage into val/test, conflicting labels, duplicates)
2. Baselines: majority class, TF-IDF + logistic regression
3. BiLSTM with random vs GloVe (6B, 100d) embeddings
4. DistilBERT fine-tuned with a hand-written PyTorch loop (AdamW, linear warm-up, fp16, early stopping)
5. Hyperparameter experiments on validation (optimiser, dropout, learning rate, max length; two seeds)
6. A single final test-set evaluation with confusion matrices and error analysis

Model selection uses the validation split only. Primary metric: macro-F1.

## Running it

Open the notebook in Colab (*File → Open notebook → GitHub*, tick *Include private repos*), select *Runtime → Change runtime type → T4 GPU*, then *Run all*. Set `QUICK_CHECK = True` first for a few-minute dry run. Results, figures and checkpoints are written to `MyDrive/CPS6003_emotion/`.
