"""
BERT + TextCNN model for text classification.

BERT (frozen, provides contextualized embeddings) + TextCNN (trainable classifier).
Only the TextCNN layers and final linear classifier are trained.
"""
import torch
import torch.nn as nn
from transformers import BertModel


class BertTextCNN(nn.Module):
    """
    Frozen BERT encoder + trainable TextCNN classifier.

    BERT outputs (B, seq_len, 768) → TextCNN with 3 kernel sizes → classifier.
    """

    def __init__(
        self,
        bert_dir: str = "../bert-base-uncased",
        num_classes: int = 4,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        num_filters: int = 100,
        dropout: float = 0.5,
    ):
        super().__init__()

        # ---- BERT (frozen) ----------------------------------------------------
        self.bert = BertModel.from_pretrained(bert_dir, local_files_only=True)
        for param in self.bert.parameters():
            param.requires_grad = False

        bert_hidden = self.bert.config.hidden_size  # 768

        # ---- TextCNN ----------------------------------------------------------
        self.convs = nn.ModuleList([
            nn.Conv1d(bert_hidden, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)
        self._init_weights()

    def _init_weights(self):
        for conv in self.convs:
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)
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

        # TextCNN: (B, 768, seq_len)
        x = hidden.permute(0, 2, 1)

        pooled = []
        for conv in self.convs:
            c = torch.relu(conv(x))            # (B, num_filters, L_out)
            c = torch.max_pool1d(c, c.size(2)).squeeze(2)  # (B, num_filters)
            pooled.append(c)

        cat = torch.cat(pooled, dim=1)  # (B, num_filters * 3)
        cat = self.dropout(cat)
        return self.fc(cat)
