"""
BiLSTM model for text classification.

Architecture:
  Embedding → BiLSTM (2 layers) → Max-pool over time → Dropout → Linear
"""
import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM for text classification.

    Uses max pooling over all LSTM hidden states, consistent with
    TextCNN's max-over-time pooling strategy.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # hidden_dim * 2 for bidirectional
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.25, 0.25)
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                # Set forget gate bias to 1 (LSTM best practice)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len) padded token indices

        Returns:
            logits: (batch_size, num_classes)
        """
        # (B, seq_len) → (B, seq_len, embed_dim)
        emb = self.embedding(x)

        # (B, seq_len, embed_dim) → (B, seq_len, hidden_dim * 2)
        lstm_out, _ = self.lstm(emb)

        # Max pooling over time dimension: (B, seq_len, H*2) → (B, H*2)
        pooled = torch.max(lstm_out, dim=1).values

        pooled = self.dropout(pooled)
        return self.fc(pooled)
