import numpy as np, pytest
from semidec.graph.relations import topk_rows, cosine_columns, dense_to_edges, build_station_relations, clip_nonneg
from semidec.baselines.naive import persistence, seasonal_naive, slot_profile, profile_forecast, evaluate

def test_topk_rows_hand_ties_and_diagonal():
    M = np.array([[9, 5, 3], [2, 9, 4], [1, 6, 9]], float)
    assert topk_rows(M, 1).tolist() == [[0, 5, 0], [0, 0, 4], [0, 6, 0]]          # diagonal never kept
    assert topk_rows(np.array([[0, 2, 2], [0, 0, 0], [0, 0, 0]], float), 1)[0].tolist() == [0, 2, 0]   # tie -> lower column
    assert topk_rows(np.zeros((2, 2)), 1).sum() == 0                              # non-positive entries are never edges
    with pytest.raises(ValueError): topk_rows(M, 0)

def test_cosine_columns_hand():
    M = np.array([[1, 2, 0, 0], [0, 0, 3, 0]], float)                              # columns: [1,0] [2,0] [0,3] [0,0]
    S = cosine_columns(M)
    assert S[0, 1] == pytest.approx(1.0) and S[0, 2] == pytest.approx(0.0) and S[3].sum() == 0 and S[:, 3].sum() == 0

def test_dense_to_edges_orientation():
    ei, w = dense_to_edges(np.array([[0, 2.0], [0, 0]]))                           # M[0,1] > 0  => message 1 -> 0
    assert ei.tolist() == [[1], [0]] and w.tolist() == [2.0]

TRANS = np.array([[0, 5, 1, 0], [2, 0, 0, 7], [0, 3, 0, 1], [4, 0, 6, 0]], float)   # [destination, origin]
DIS = np.eye(4) + 0.5 * (1 - np.eye(4))

def test_full_variant_connectivity_is_top1_origin_per_destination():
    r = build_station_relations("full", DIS, TRANS, np.zeros((5, 4)), (0, 5), k=1)
    assert set(r) == {"connectivity", "proximity", "destination"}
    ei, _ = dense_to_edges(r["connectivity"])
    assert ei.tolist() == [[1, 3, 1, 2], [0, 1, 2, 3]]                              # sources are the top origin of each row
    assert np.diag(r["proximity"]).sum() == 0                                       # no self loops (GCNConv adds them)

def test_leakfree_variant_ignores_the_test_period_and_has_no_negative_weights():
    t = np.arange(10, dtype=float)
    pick = np.stack([t, 2 * t, 10 - t], 1)                                          # node 2 is anti-correlated with 0 and 1
    a = build_station_relations("leakfree", DIS[:3, :3], TRANS[:3, :3], pick, (0, 6), k=2)
    pick2 = pick.copy(); pick2[6:] += 1000.0 * np.random.RandomState(0).rand(4, 3)   # change ONLY the test steps
    b = build_station_relations("leakfree", DIS[:3, :3], TRANS[:3, :3], pick2, (0, 6), k=2)
    assert set(a) == {"proximity", "correlation"}
    assert all(np.array_equal(a[k], b[k]) for k in a)                               # no leakage from steps >= 6
    assert a["correlation"].min() >= 0 and a["correlation"][2].sum() == 0           # negative correlations clipped away
    assert a["correlation"][0, 1] == pytest.approx(1.0)
    with pytest.raises(ValueError): build_station_relations("x", DIS, TRANS, pick, (0, 6))

S = np.arange(24, dtype=float)[:, None] * np.ones((1, 2))                            # T=24, N=2

def test_naive_forecasters_hand():
    assert persistence(S, 5, 3).tolist() == [[4, 4]] * 3
    assert seasonal_naive(S, 10, 2, period=4).tolist() == [[6, 6], [7, 7]]
    P = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), 6)[:, None]
    prof = slot_profile(P, (0, 8), period=4)
    assert prof[:, 0].tolist() == [1, 2, 3, 4]
    assert profile_forecast(prof, 9, 3, period=4)[:, 0].tolist() == [2, 3, 4]
    with pytest.raises(ValueError): seasonal_naive(S, 2, 2, period=4)

def test_evaluate_perfect_and_off_by_one():
    starts = [10, 11]
    perfect = evaluate(S, S, starts, 2, lambda s, t: s[t:t + 2])
    assert perfect["rmse"] == 0 and perfect["mae"] == 0
    off = evaluate(S, S, starts, 2, lambda s, t: s[t:t + 2] + 1.0)
    assert off["rmse"] == pytest.approx(1.0) and off["mae"] == pytest.approx(1.0)
