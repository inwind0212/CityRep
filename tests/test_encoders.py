"""The models rebuilt in cityrep/encoders.py against vectors computed with the authors' code (reference_encoders.npz).

Needs the weights in $CITYREP_RAW/weights; models without weights are skipped.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from builders.embeddings import encoder
from builders.raw import RAW
from cityrep.data import CITIES
from cityrep.encoders import Aether

REFERENCE = np.load(Path(__file__).parent / "reference_encoders.npz")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model", ["pe", "geoclip", "satclip", "calliper", "space2vec", "aether"])
def test_against_authors_code(model, device):
    for city in CITIES:
        try:
            if model == "aether":
                X = Aether(RAW / f"weights/aether/{city}.pth", device)(torch.from_numpy(REFERENCE["pixels"]).to(device))
            else:
                X = encoder(model, city, device)(REFERENCE[f"{city}.lon"], REFERENCE[f"{city}.lat"])
        except FileNotFoundError as missing:
            pytest.skip(str(missing))
        # GeoCLIP works in single precision with large phase angles, so its last digits depend on the processor
        np.testing.assert_allclose(unit(X.cpu().numpy()), unit(REFERENCE[f"{city}.{model}"]), atol=2e-4 if model == "geoclip" else 2e-5)
