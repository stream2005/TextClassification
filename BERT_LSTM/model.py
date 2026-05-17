"""
BERT + BiLSTM model for text classification.

BERT (frozen, provides contextualized embeddings) + BiLSTM (trainable classifier).
Only the BiLSTM layers and final linear classifier are trained.
"""
import torch
import torch.nn as nn
from transformers import BertModel


class BertBiLSTM(nn.Module):
    """
    Frozen BERT encoder + trainable BiLSTM classifier.

    BERT outputs (B, seq_len, 768) → BiLSTM → max-pool over time → classifier.
    """

    def __init__(
        self,
        bert_dir: str = "../bert-base-uncased",
        num_classes: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()

        # ---- BERT (frozen) ----------------------------------------------------
        self.bert = BertModel.from_pretrained(bert_dir, local_files_only=True)
        for param in self.bert.parameters():
            param.requires_grad = False

        bert_hidden = self.bert.config.hidden_size  # 768

        # ---- BiLSTM ------------------------------------------------------------
        self.lstm = nn.LSTM(
            input_size=bert_hidden,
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
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)  # forget gate bias
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (B, seq_len)
            attention_mask: (B, seq_len)

        Returns:
            logits: (B, num_classes)
        """
        # BERT: (B, seq_len) → (B, seq_len, 768)
        with torch.no_grad():
            bert_out = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        hidden = bert_out.last_hidden_state  # (B, seq_len, 768)

        # BiLSTM: (B, seq_len, 768) → (B, seq_len, hidden_dim * 2)
        lstm_out, _ = self.lstm(hidden)

        # Max pooling over time: (B, seq_len, H*2) → (B, H*2)
        pooled = torch.max(lstm_out, dim=1).values

        pooled = self.dropout(pooled)
        return self.fc(pooled)
