import numpy as np, pytest
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from semidec.model.hetgnn_lstm import HetGNNLSTM
from semidec.v2.scenarios_torch import output_discrepancy

def sym(n, edges, w=1.0):
    M = np.zeros((n, n))
    for i, j in edges: M[i, j] = M[j, i] = w
    return M

def test_discrepancy_is_zero_for_the_same_graph_and_positive_when_edges_are_lost():
    torch.manual_seed(0)
    rel = ("proximity", "correlation")
    model = HetGNNLSTM(lstm_layers=2, relations=rel)
    full = {"proximity": sym(5, [(0, 1), (1, 2), (2, 3), (3, 4)]), "correlation": sym(5, [(0, 4), (1, 3)], 0.7)}
    x = np.arange(5 * 216).reshape(5, 216) / 500.0
    assert output_discrepancy(model, x, full, full)["relative_l2"] < 1e-6
    lost = {"proximity": full["proximity"], "correlation": np.zeros((5, 5))}
    d = output_discrepancy(model, x, full, lost)
    assert d["relative_l2"] > 1e-4 and d["mean_abs_diff"] > 0


from semidec.v2.scenarios_torch import embedding_discrepancy, input_sensitivity

def _setup():
    torch.manual_seed(0)
    model = HetGNNLSTM(lstm_layers=2, relations=("proximity", "correlation"))
    full = {"proximity": sym(5, [(0, 1), (1, 2), (2, 3), (3, 4)]), "correlation": sym(5, [(0, 4), (1, 3)], 0.7)}
    return model, full, np.arange(5 * 216).reshape(5, 216) / 500.0

def test_embedding_discrepancy_zero_for_same_graph_and_one_for_no_edges():
    model, full, x = _setup()
    same = embedding_discrepancy(model, x, full, full)
    assert same["relative_l2"] < 1e-6 and same["share_of_max"] < 1e-6
    empty = {k: np.zeros((5, 5)) for k in full}
    none = embedding_discrepancy(model, x, full, empty)
    assert none["share_of_max"] == pytest.approx(1.0, abs=1e-6) and none["no_edges_relative_l2"] > 1e-4

def test_embedding_discrepancy_detects_a_lost_relation():
    model, full, x = _setup()
    lost = {"proximity": full["proximity"], "correlation": np.zeros((5, 5))}
    d = embedding_discrepancy(model, x, full, lost)
    assert d["relative_l2"] > 1e-5 and np.isfinite(d["share_of_max"])

def test_input_sensitivity_is_zero_for_scale_one():
    model, full, x = _setup()
    assert input_sensitivity(model, x, full, scale=1.0) == pytest.approx(0.0, abs=1e-7)
    assert input_sensitivity(model, x, full, scale=1.1) >= 0.0
