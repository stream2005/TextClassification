"""
PyTorch Dataset and DataLoader for TextCNN.

Unlike FastText (EmbeddingBag with offsets), TextCNN needs padded sequences
of uniform length: (batch_size, seq_len).
"""
import torch
from torch.utils.data import Dataset, DataLoader


class AGNewsDataset(Dataset):
    """PyTorch Dataset for TextCNN — returns (token_ids_tensor, label)."""

    def __init__(self, ids: list[list[int]], labels: torch.Tensor):
        self.ids = ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        return torch.tensor(self.ids[idx], dtype=torch.long), self.labels[idx]


def collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor]]):
    """
    Collate for TextCNN: pad sequences to the max length in the batch.

    Returns:
        inputs: (batch_size, max_seq_len) padded token ids
        labels: (batch_size,) tensor of labels
    """
    ids, labels = zip(*batch)
    inputs = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0)
    labels = torch.stack(labels)
    return inputs, labels


def create_dataloaders(
    train_ids: list[list[int]],
    eval_ids: list[list[int]],
    train_labels: torch.Tensor,
    eval_labels: torch.Tensor,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Create training and evaluation DataLoaders for TextCNN."""
    train_dataset = AGNewsDataset(train_ids, train_labels)
    eval_dataset = AGNewsDataset(eval_ids, eval_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, eval_loader
