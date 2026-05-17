"""
Standard FastText model for text classification.

Architecture: EmbeddingBag (mean pooling) → Linear → output.
This is the architecture from "Bag of Tricks for Efficient Text Classification"
(Joulin et al., 2017).
"""
import torch
import torch.nn as nn


class FastText(nn.Module):
    """
    FastText classification model.

    Uses EmbeddingBag with mean mode for efficient averaging of word embeddings
    followed by a linear classification layer.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        num_classes: int = 4,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
            mode="mean",
        )
        self.fc = nn.Linear(embedding_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.25, 0.25)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(
        self,
        inputs: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            inputs: (total_tokens,) flat tensor of word indices
            offsets: (batch_size,) cumulative offsets for EmbeddingBag

        Returns:
            logits: (batch_size, num_classes)
        """
        embedded = self.embedding(inputs, offsets)  # (B, embed_dim)
        return self.fc(embedded)  # (B, num_classes)
