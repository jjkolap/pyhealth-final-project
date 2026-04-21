import torch
from pyhealth.models.radiology_gru import RadiologyGRU


class DummyDataset:
    input_schema = {"text": {"type": "tensor", "dim": 2}}
    output_schema = {"label": {"type": "label"}}


def run_experiment(name):
    model = RadiologyGRU(
        dataset=DummyDataset(),
        feature_key="text",
        label_key="label",
        mode="binary",
    )

    x = torch.randint(0, 100, (10, 5))
    y = torch.randint(0, 2, (10,)).float().view(-1, 1)

    out = model(text=x, label=y)

    print(f"{name}:")
    print("  logit shape:", out["logit"].shape)
    print("  y_prob shape:", out["y_prob"].shape)
    print("  loss:", out["loss"].item())


if __name__ == "__main__":
    run_experiment("baseline")
    run_experiment("ablation_run")