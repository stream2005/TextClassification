"""
TextCNN model for text classification (Kim 2014).

Architecture:
  Embedding → Conv1d (3 kernel sizes) → ReLU → MaxPool1d → Concat → Dropout → Linear
"""
import torch
import torch.nn as nn


class TextCNN(nn.Module):
    """
    Convolutional Neural Network for Sentence Classification (Kim, EMNLP 2014).

    Uses multiple parallel 1D convolutions with different kernel sizes,
    max-over-time pooling, and a final linear classifier.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        num_classes: int = 4,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        num_filters: int = 100,
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.25, 0.25)
        for conv in self.convs:
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len) padded token indices

        Returns:
            logits: (batch_size, num_classes)
        """
        # (B, seq_len) → (B, seq_len, embed_dim) → (B, embed_dim, seq_len)
        emb = self.embedding(x).permute(0, 2, 1)

        # Each conv: (B, embed_dim, seq_len) → (B, num_filters, L_out)
        # ReLU → max-over-time pooling → (B, num_filters)
        pooled = []
        for conv in self.convs:
            c = torch.relu(conv(emb))
            c = torch.max_pool1d(c, c.size(2)).squeeze(2)
            pooled.append(c)

        # (B, num_filters * len(kernel_sizes))
        cat = torch.cat(pooled, dim=1)
        cat = self.dropout(cat)
        return self.fc(cat)
