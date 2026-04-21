import torch
from pyhealth.models.radiology_gru import RadiologyGRU


class DummyDataset:
    input_schema = {"text": {"type": "tensor", "dim": 2}}
    output_schema = {"label": {"type": "label"}}


def test_forward():
    model = RadiologyGRU(
        dataset=DummyDataset(),
        feature_key="text",
        label_key="label",
        mode="binary",
    )

    batch = {
        "text": torch.randint(0, 100, (2, 5)),
        "label": torch.tensor([1.0, 0.0]),
    }

    out = model(**batch)

    assert "logit" in out
    assert "y_prob" in out
    assert out["logit"].shape == (2, 1)