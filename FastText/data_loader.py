"""
PyTorch Dataset and DataLoader for AG News with FastText batching.
"""
import torch
from torch.utils.data import Dataset, DataLoader


class AGNewsDataset(Dataset):
    """PyTorch Dataset that yields (token_ids_tensor, label, offsets) for EmbeddingBag."""

    def __init__(self, ids: list[list[int]], labels: torch.Tensor):
        self.ids = ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        return torch.tensor(self.ids[idx], dtype=torch.long), self.labels[idx]


def collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor]]):
    """
    Collate for EmbeddingBag: concatenate all token ids and track offsets.

    Returns:
        inputs: (total_tokens,) flat tensor of token ids
        labels: (batch_size,) tensor of labels
        offsets: (batch_size,) tensor of cumulative offsets for EmbeddingBag
    """
    ids, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in ids], dtype=torch.long)
    offsets = torch.cat([torch.tensor([0], dtype=torch.long), lengths.cumsum(0)[:-1]])
    inputs = torch.cat(ids)
    labels = torch.stack(labels)
    return inputs, labels, offsets


def create_dataloaders(
    train_ids: list[list[int]],
    eval_ids: list[list[int]],
    train_labels: torch.Tensor,
    eval_labels: torch.Tensor,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Create training and evaluation DataLoaders."""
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
