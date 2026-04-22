import torch
import torch.nn as nn
from pyhealth.models.radiology_gru import RadiologyGRU


class DummyDataset:
    input_schema = {"text": {"type": "tensor", "dim": 2}}
    output_schema = {"label": {"type": "label"}}


def run_experiment():
    model = RadiologyGRU(
        dataset=DummyDataset(),
        feature_key="text",
        label_key="label",
        mode="binary",
    )

    x = torch.randint(0, 100, (10, 5))
    y = torch.randint(0, 2, (10,)).float().view(-1, 1)

    # GRU model
    out = model(text=x, label=y)
    print("GRU Model:")
    print("  logit shape:", out["logit"].shape)
    print("  y_prob shape:", out["y_prob"].shape)
    print("  loss:", out["loss"].item())

    # Baseline model: average embeddings -> linear layer
    x_emb = model.embedding(x)
    avg = x_emb.mean(dim=1)
    baseline_logit = model.fc(avg)

    loss_fn = nn.BCEWithLogitsLoss()
    baseline_loss = loss_fn(baseline_logit, y)

    print("Baseline Model:")
    print("  logit shape:", baseline_logit.shape)
    print("  loss:", baseline_loss.item())


if __name__ == "__main__":
    run_experiment()