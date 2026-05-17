"""
AG News data preprocessing for BERT+TextCNN.

Uses BERT WordPiece tokenizer (from local bert-base-uncased) to produce
input_ids and attention_masks. Truncates/pads to max_seq_len.
"""
import os
from datetime import datetime

import torch
from transformers import BertTokenizer


def load_and_preprocess(
    data_dir: str = "../ag_news/data",
    bert_dir: str = "../bert-base-uncased",
    max_seq_len: int = 128,
) -> tuple[
    list[list[int]],  # train input_ids
    list[list[int]],  # train attention_masks
    list[list[int]],  # test input_ids
    list[list[int]],  # test attention_masks
    torch.Tensor,     # train labels
    torch.Tensor,     # test labels
]:
    """
    Load AG News parquet files and tokenize with BERT tokenizer.

    Returns pre-tokenized input_ids and attention_masks as plain lists of lists
    (GPU tensors built during collation to avoid OOM).
    """
    import pandas as pd

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading BERT tokenizer from {bert_dir}")
    tokenizer = BertTokenizer.from_pretrained(bert_dir, local_files_only=True)

    train_path = os.path.join(data_dir, "train-00000-of-00001.parquet")
    test_path = os.path.join(data_dir, "test-00000-of-00001.parquet")

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    train_texts = train_df["text"].tolist()
    train_labels = torch.tensor(train_df["label"].tolist(), dtype=torch.long)
    test_texts = test_df["text"].tolist()
    test_labels = torch.tensor(test_df["label"].tolist(), dtype=torch.long)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] Tokenizing {len(train_texts)} train + {len(test_texts)} test texts...")

    def batch_tokenize(texts: list[str], desc: str) -> tuple[list[list[int]], list[list[int]]]:
        input_ids, attention_masks = [], []
        for i, text in enumerate(texts):
            if i % 10000 == 0:
                print(f"  {desc}: {i}/{len(texts)}")
            encoded = tokenizer(
                text,
                max_length=max_seq_len,
                truncation=True,
                padding="max_length",
                return_tensors=None,  # plain lists
            )
            input_ids.append(encoded["input_ids"])
            attention_masks.append(encoded["attention_mask"])
        print(f"  {desc}: {len(texts)}/{len(texts)} done")
        return input_ids, attention_masks

    train_input_ids, train_attention_masks = batch_tokenize(train_texts, "train")
    test_input_ids, test_attention_masks = batch_tokenize(test_texts, "test")

    print(f"[{datetime.now().strftime('%H:%M:%S')}] "
          f"Train: {len(train_input_ids)}  Test: {len(test_input_ids)}")

    return (train_input_ids, train_attention_masks,
            test_input_ids, test_attention_masks,
            train_labels, test_labels)
