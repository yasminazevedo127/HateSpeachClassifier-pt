import torch
import torch.nn as nn
from transformers import AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

class BerTimbauTransferLearning(nn.Module):
    def __init__(
        self, 
        model_name="neuralmind/bert-base-portuguese-cased", 
        num_labels=13, 
        num_last_layers=4, 
        pooling="mean_max", 
        hidden_dim=256, 
        dropout=0.3,
        num_dropout_samples=4,
        unfreeze_layers=0
    ):
        super().__init__()
        assert pooling in {"mean", "mean_max"}
        self.bert = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        for p in self.bert.parameters():
            p.requires_grad = False
        self.bert.eval()

        self.unfreeze_layers = int(unfreeze_layers)
        self._unfrozen_count = 0
        if self.unfreeze_layers > 0:
            encoder_layers = self.bert.encoder.layer
            self._unfrozen_count = min(self.unfreeze_layers, len(encoder_layers))
            for layer in encoder_layers[-self._unfrozen_count:]:
                for p in layer.parameters():
                    p.requires_grad = True

        hidden_size = self.bert.config.hidden_size
        self.num_last_layers = num_last_layers
        self.pooling = pooling
        self.num_dropout_samples = num_dropout_samples
        self.layer_logits = nn.Parameter(torch.zeros(num_last_layers))
        feat_dim = hidden_size * (2 if pooling == "mean_max" else 1)
        self.norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(dropout)

        if hidden_dim > 0:
            self.fc1 = nn.Linear(feat_dim, hidden_dim)
            self.act = nn.GELU()
            self.out = nn.Linear(hidden_dim, num_labels)
        else:
            self.fc1, self.act = None, None
            self.out = nn.Linear(feat_dim, num_labels)

    def train(self, mode=True):
        super().train(mode)
        self.bert.eval()
        if self._unfrozen_count > 0 and mode:
            for layer in self.bert.encoder.layer[-self._unfrozen_count:]:
                layer.train(True)
        return self

    def _pool(self, x, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        mean = (x * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        if self.pooling == "mean":
            return mean
        mx = x.masked_fill(mask == 0, torch.finfo(x.dtype).min).max(1).values
        return torch.cat([mean, mx], dim=-1)

    def _head(self, feats):
        h = self.dropout(feats)
        if self.fc1 is not None:
            h = self.dropout(self.act(self.fc1(h)))
        return self.out(h)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        if self._unfrozen_count > 0:
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            hidden = torch.stack(outputs.hidden_states[-self.num_last_layers:])
        else:
            with torch.no_grad():
                outputs = self.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                hidden = torch.stack(outputs.hidden_states[-self.num_last_layers:])

        w = torch.softmax(self.layer_logits, dim=0).view(-1, 1, 1, 1)
        x = (w * hidden).sum(dim=0)
        feats = self.norm(self._pool(x, attention_mask))

        if self.training and self.num_dropout_samples > 1:
            logits = torch.stack(
                [self._head(feats) for _ in range(self.num_dropout_samples)]
            ).mean(0)
        else:
            logits = self._head(feats)
        return logits
