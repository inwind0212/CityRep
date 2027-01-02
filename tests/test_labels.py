"""Labels that cannot be right stop the build of the data."""
import numpy as np
import pandas as pd
import pytest

from builders.finish import check_labels
from cityrep.data import AGE_BINS, Units


def units(kind, values, task="t"):
    table = pd.DataFrame({"lon": np.zeros(len(values)), "lat": np.zeros(len(values))})
    if kind == "distribution":
        table[list(AGE_BINS)] = values
    else:
        table["y"] = values
    return Units(task, "c", kind, "points", table, card={"classes": ["a", "b"]} if kind == "classification" else {})


def test_good_labels_pass():
    check_labels(units("distribution", np.full((3, 10), 0.1)))
    check_labels(units("regression", [0.0, 2.5]))
    check_labels(units("regression", [-3.0, 2.5], task="lst"))
    check_labels(units("classification", [0, 1]))


@pytest.mark.parametrize("bad", [
    units("distribution", np.r_[[[-0.001, 0.101] + [0.1125] * 8], np.full((2, 10), 0.1)]),
    units("distribution", np.r_[np.zeros((1, 10)), np.full((2, 10), 0.1)]),
    units("regression", [1.0, np.nan]),
    units("regression", [1.0, -1.0]),
    units("classification", [0, 2]),
])
def test_bad_labels_stop(bad):
    with pytest.raises(ValueError):
        check_labels(bad)


def test_points_at_the_edge_of_the_settlements(monkeypatch):
    """A point is left out if the centre of its 10 m pixel is outside; that only happens within half a pixel diagonal of the edge."""
    from pyproj import Transformer
    from rasterio.transform import from_origin

    from builders import world_landuse as lu

    mask = np.zeros((9, 9), bool)
    mask[4, 4] = True  # one cell of 1 km in the Mollweide grid
    crs, x0, y0 = "ESRI:54009", 300_000, 5_000_000
    monkeypatch.setattr(lu, "settlement_mask", lambda: (mask, ~from_origin(x0, y0, 1000, 1000), crs))
    x, y = np.random.default_rng(0).uniform(0, 1000, (2, 200_000))
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x0 + 4000 + x, y0 - 5000 + y)
    inside = lu.pixel_inside((lon, lat))
    edge = np.minimum.reduce([x, 1000 - x, y, 1000 - y])
    assert inside[edge > 9].all() and 0.002 < (~inside).mean() < 0.02 and edge[~inside].max() < 9
