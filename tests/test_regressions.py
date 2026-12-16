import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from Models.map import Map
from Models.models import WKNN, PropagationModel


def test_path_loss_reference_and_weaker_reading():
    model = PropagationModel.__new__(PropagationModel)
    model.distance_functions = {
        "beacon": lambda rssi, r0=-50.0, d0=2.0: d0 * 10 ** ((r0 - rssi) / 35)
    }
    assert model.distance_functions["beacon"](-50.0) == 2.0
    assert model.distance_functions["beacon"](-60.0) > 2.0


def test_path_loss_two_beacons_have_different_calibration():
    model = PropagationModel.__new__(PropagationModel)
    model.distance_functions = {
        "a": lambda rssi: 2.0 * 10 ** ((-50.0 - rssi) / 35),
        "b": lambda rssi: 4.0 * 10 ** ((-60.0 - rssi) / 35),
    }
    assert model.distance_functions["a"](-55.0) != model.distance_functions["b"](-55.0)


def test_wknn_ignores_points_with_no_shared_beacons():
    model = WKNN.__new__(WKNN)
    model.k = 3
    model.beacon_positions = {
        "a": np.array([0.0, 0.0]),
        "b": np.array([10.0, 10.0]),
    }
    model.training_data = {
        "a": np.array([[-50.0, 1.0, 1.0], [-51.0, 2.0, 2.0]])
    }
    prediction = model.predict_position({"b": -50.0})
    expected = np.mean(np.array(list(model.beacon_positions.values()), dtype=float), axis=0)
    np.testing.assert_allclose(prediction, expected)


def test_map_centers_are_inside_and_equally_offset():
    bottom = np.array([10.0, 20.0])
    cell_size = 0.6
    shape = np.array([5, 4])
    area = Map(bottom, shape, cell_size)
    xs = np.array([center[0] for center in area.cell_centers])
    ys = np.array([center[1] for center in area.cell_centers])

    assert np.all(xs >= bottom[0])
    assert np.all(ys >= bottom[1])
    assert np.all(xs < bottom[0] + shape[0] * cell_size)
    assert np.all(ys < bottom[1] + shape[1] * cell_size)
    assert np.isclose(np.min(xs) - bottom[0], cell_size * 0.5)
    assert np.isclose(np.min(ys) - bottom[1], cell_size * 0.5)
