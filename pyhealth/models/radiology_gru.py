import torch
import torch.nn as nn
from pyhealth.models import BaseModel


class RadiologyGRU(BaseModel):
    def __init__(self, dataset, feature_key, label_key, mode):
        super().__init__(dataset)

        self.feature_key = feature_key
        self.label_key = label_key
        self.mode = mode

        self.embedding = nn.Embedding(100, 32)
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.fc = nn.Linear(32, 1)

    def forward(self, **kwargs):
        x = kwargs[self.feature_key]
        y_true = kwargs.get(self.label_key, None)

        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.long)

        x = self.embedding(x)
        _, h = self.gru(x)

        logit = self.fc(h[-1])
        y_prob = torch.sigmoid(logit)

        output = {
            "logit": logit,
            "y_prob": y_prob,
        }

        if y_true is not None:
            if not torch.is_tensor(y_true):
                y_true = torch.tensor(y_true, dtype=torch.float32).view(-1, 1)
            else:
                y_true = y_true.float().view(-1, 1)

            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(logit, y_true)

            output["loss"] = loss
            output["y_true"] = y_true

        return output