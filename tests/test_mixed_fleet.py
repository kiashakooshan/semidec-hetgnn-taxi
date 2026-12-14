import numpy as np
import torch

from scripts.v2_mixed_fleet import fleet, history, load_data, make_forecast, OUT
from semidec.v2.fleet_model import FleetDemand


def test_initial_mix_and_capacity():
    owner = np.repeat(np.arange(5), 4)
    for seed in (7, 19, 31):
        pos, types = fleet(owner, seed)
        for region in range(5):
            np.testing.assert_array_equal(np.bincount(types[owner[pos] == region]), [42, 6, 12])


def test_forecast_has_no_current_or_future_pickups():
    demand = np.arange(200 * 20).reshape(200, 20)
    original = history(demand, 75)
    demand[75:] = 0
    np.testing.assert_array_equal(original, history(demand, 75))


def test_mixed_snapshots_do_not_cross_batch_boundaries():
    torch.manual_seed(19)
    model = FleetDemand(np.ones((5, 5)), True).eval()
    seq = torch.randn(2, 5, 8, 4)
    idle = torch.tensor([[0, -1, 1, 2], [-1, -1, -1, -1]])
    types = torch.tensor([[0, 0, 1, 2], [0, 0, 1, 2]])
    together = model(seq, idle, types)
    assert torch.isfinite(together).all()
    for i in range(2):
        torch.testing.assert_close(together[i], model(seq[i:i+1], idle[i:i+1], types[i:i+1])[0])


def test_bundle_and_trained_forecasts():
    data = load_data()
    assert data["starts"][768] + 317473 == len(data["trips"])
    np.testing.assert_allclose(data["demand"][:768].reshape(16, 48, -1).mean(0), data["profile"])
    pos, kinds = fleet(data["owner"], 7)
    for name in ("transformer", "hybrid"):
        predict = make_forecast(data, name, OUT)
        first = predict(768, pos, kinds)
        assert first.shape == (20,) and np.isfinite(first).all() and first.min() >= 0
        empty = predict(768, np.full_like(pos, -1), kinds)
        assert np.allclose(first, empty) == (name == "transformer")


def test_cached_aggregation_handles_changes_in_supply():
    torch.manual_seed(31)
    model = FleetDemand(np.ones((5, 5)), True).eval()
    seq = torch.randn(3, 5, 8, 4)
    idle = torch.tensor([[0, 0, 0, 4], [-1, -1, -1, -1], [1, 2, 1, -1]])
    types = torch.tensor([[0, 0, 1, 2]]).expand(3, -1)
    with torch.inference_mode():
        expected = model(seq, idle, types)
        model.cache_messages()
        torch.testing.assert_close(model(seq, idle, types), expected)
