"""
PyTorch Dataset and DataLoader for BERT+TextCNN.

Yields (input_ids, attention_mask, label) with padding already applied
during preprocessing (max_seq_len fixed-length padding).
"""
import torch
from torch.utils.data import Dataset, DataLoader


class AGNewsBertDataset(Dataset):
    """Returns (input_ids_tensor, attention_mask_tensor, label)."""

    def __init__(
        self,
        input_ids: list[list[int]],
        attention_masks: list[list[int]],
        labels: torch.Tensor,
    ):
        self.input_ids = input_ids
        self.attention_masks = attention_masks
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.input_ids[idx], dtype=torch.long),
            torch.tensor(self.attention_masks[idx], dtype=torch.long),
            self.labels[idx],
        )


def collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """
    Stack already-padded sequences.

    Returns:
        input_ids: (batch_size, max_seq_len)
        attention_mask: (batch_size, max_seq_len)
        labels: (batch_size,)
    """
    input_ids, attention_masks, labels = zip(*batch)
    input_ids = torch.stack(input_ids)
    attention_masks = torch.stack(attention_masks)
    labels = torch.stack(labels)
    return input_ids, attention_masks, labels


def create_dataloaders(
    train_input_ids: list[list[int]],
    train_attention_masks: list[list[int]],
    eval_input_ids: list[list[int]],
    eval_attention_masks: list[list[int]],
    train_labels: torch.Tensor,
    eval_labels: torch.Tensor,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Create training and evaluation DataLoaders."""
    train_dataset = AGNewsBertDataset(train_input_ids, train_attention_masks, train_labels)
    eval_dataset = AGNewsBertDataset(eval_input_ids, eval_attention_masks, eval_labels)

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
