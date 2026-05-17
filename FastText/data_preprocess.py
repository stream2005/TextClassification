"""
AG News data preprocessing for FastText.
Loads parquet files, tokenizes text, builds vocabulary.
"""
import re
import os
from collections import Counter

import pandas as pd
import torch


def tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def build_vocab(
    texts: list[str],
    min_freq: int = 2,
    max_size: int = 50000,
) -> dict[str, int]:
    """
    Build word-to-index vocabulary from tokenized texts.
    Special tokens: <PAD>=0, <UNK>=1
    """
    counter = Counter()
    for text in texts:
        tokens = tokenize(text)
        counter.update(tokens)

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.most_common(max_size - 2):
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def texts_to_ids(texts: list[str], vocab: dict[str, int]) -> list[list[int]]:
    """Convert list of texts to list of token id lists."""
    ids = []
    for text in texts:
        tokens = tokenize(text)
        ids.append([vocab.get(t, vocab["<UNK>"]) for t in tokens])
    return ids


def load_and_preprocess(
    data_dir: str = "../ag_news/data",
    max_size: int = 50000,
    min_freq: int = 2,
) -> tuple[list[list[int]], list[list[int]], torch.Tensor, torch.Tensor, dict[str, int]]:
    """
    Load AG News from parquet, preprocess, split train into train/eval.

    Returns:
        train_ids: token id lists for training
        eval_ids: token id lists for evaluation
        train_labels: tensor of training labels
        eval_labels: tensor of evaluation labels
        vocab: word-to-index vocabulary
    """
    train_path = os.path.join(data_dir, "train-00000-of-00001.parquet")
    test_path = os.path.join(data_dir, "test-00000-of-00001.parquet")

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    train_texts = train_df["text"].tolist()
    train_labels_raw = train_df["label"].tolist()
    test_texts = test_df["text"].tolist()
    test_labels_raw = test_df["label"].tolist()

    vocab = build_vocab(train_texts, min_freq=min_freq, max_size=max_size)

    train_ids = texts_to_ids(train_texts, vocab)
    test_ids = texts_to_ids(test_texts, vocab)

    train_labels = torch.tensor(train_labels_raw, dtype=torch.long)
    test_labels = torch.tensor(test_labels_raw, dtype=torch.long)

    return train_ids, test_ids, train_labels, test_labels, vocab


def save_vocab(vocab: dict[str, int], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(vocab, path)


def load_vocab(path: str) -> dict[str, int]:
    return torch.load(path, weights_only=False)


if __name__ == "__main__":
    train_ids, test_ids, train_labels, test_labels, vocab = load_and_preprocess()
    print(f"Vocab size: {len(vocab)}")
    print(f"Train samples: {len(train_ids)}")
    print(f"Test samples: {len(test_ids)}")
    print(f"Labels (train): {train_labels.shape}, (test): {test_labels.shape}")

    save_vocab(vocab, "checkpoints/vocab.pt")
    print("Vocab saved to checkpoints/vocab.pt")
