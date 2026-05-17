"""
BERT + BiLSTM model for text classification (optimized version).

Improvements over the baseline:
  1. Attention pooling (learned weights) replaces max pooling
  2. BERT [CLS] token concatenated with LSTM output
  3. LayerNorm after BERT for training stability
  4. Multi-layer classifier head with GELU
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel


class BertBiLSTM(nn.Module):
    """
    Frozen BERT encoder + trainable BiLSTM with attention pooling.

    BERT → LayerNorm → BiLSTM → Attention Pooling ──→ Concat → MLP head → logits
                           [CLS] token ──────────────→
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

        # ---- LayerNorm after BERT ---------------------------------------------
        self.bert_norm = nn.LayerNorm(bert_hidden)

        # ---- BiLSTM ------------------------------------------------------------
        self.lstm = nn.LSTM(
            input_size=bert_hidden,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_output_dim = hidden_dim * 2  # bidirectional

        # ---- Attention pooling ------------------------------------------------
        # Learns a scalar score per timestep, then softmax over time
        self.attn_query = nn.Linear(lstm_output_dim, 1)

        # ---- Classifier head (multi-layer) -------------------------------------
        # Input: lstm_output_dim (attention-pooled) + bert_hidden ([CLS])
        head_input_dim = lstm_output_dim + bert_hidden
        head_hidden_dim = lstm_output_dim  # keep the hidden layer same size

        self.classifier = nn.Sequential(
            nn.LayerNorm(head_input_dim),
            nn.Linear(head_input_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.attn_query.weight)
        nn.init.zeros_(self.attn_query.bias)

        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)

        # Classifier weights are initialized by nn.Linear defaults (kaiming_uniform)
        # which works well with GELU, so no override needed.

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
        # ---- BERT ------------------------------------------------------------
        with torch.no_grad():
            bert_out = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        hidden = bert_out.last_hidden_state   # (B, seq_len, 768)
        cls_token = bert_out.pooler_output     # (B, 768)  BERT's pooled [CLS]

        # ---- LayerNorm → LSTM ------------------------------------------------
        hidden = self.bert_norm(hidden)        # (B, seq_len, 768)
        lstm_out, _ = self.lstm(hidden)        # (B, seq_len, H*2)

        # ---- Attention pooling -----------------------------------------------
        # Compute attention scores and do weighted sum over time
        attn_scores = self.attn_query(lstm_out).squeeze(-1)  # (B, seq_len)

        # Mask padded positions so they don't contribute
        # attention_mask: 1 for real tokens, 0 for padding
        attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e9)

        attn_weights = F.softmax(attn_scores, dim=1).unsqueeze(1)  # (B, 1, seq_len)
        lstm_pooled = torch.bmm(attn_weights, lstm_out).squeeze(1)  # (B, H*2)

        # ---- Combine with [CLS] ----------------------------------------------
        combined = torch.cat([lstm_pooled, cls_token], dim=1)  # (B, H*2 + 768)

        return self.classifier(combined)
