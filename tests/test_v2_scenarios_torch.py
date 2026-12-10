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
