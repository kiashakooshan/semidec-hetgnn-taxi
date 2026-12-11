"""Output discrepancy of the (v1) model between two graphs, with the SAME weights.  With an untrained model this measures only the
structural effect of dropping edges; the number must be recomputed with trained weights (then it is the accuracy cost of SC2 / SC3)."""
from __future__ import annotations
import numpy as np


def output_discrepancy(model, x, rel_full: dict, rel_sc: dict, relations=None) -> dict:
    import torch
    from ..graph.relations import dense_to_edges
    relations = tuple(relations) if relations else tuple(model.gnn.layers[0].relations)

    def run(rel):
        ei, ew = {}, {}
        for name in relations:
            e, w = dense_to_edges(rel[name])
            ei[name], ew[name] = torch.from_numpy(e), torch.from_numpy(w).float()
        with torch.no_grad():
            return model.eval()(torch.as_tensor(np.asarray(x)).float(), ei, ew).numpy()
    y1, y2 = run(rel_full), run(rel_sc)
    return dict(relative_l2=float(np.linalg.norm(y2 - y1) / max(np.linalg.norm(y1), 1e-12)),
                mean_abs_diff=float(np.abs(y2 - y1).mean()))


def _embeddings(model, x, rel: dict, relations):
    import torch
    from ..graph.relations import dense_to_edges
    ei, ew = {}, {}
    for name in relations:
        e, w = dense_to_edges(rel[name])
        ei[name], ew[name] = torch.from_numpy(e), torch.from_numpy(w).float()
    with torch.no_grad():
        return model.eval().gnn(torch.as_tensor(np.asarray(x)).float(), ei, ew).numpy()


def embedding_discrepancy(model, x, rel_full: dict, rel_sc: dict, relations=None) -> dict:
    """Difference of the hetGNN EMBEDDINGS (before the LSTM) between SC1 and a scenario, same weights.
    `share_of_max` = this difference divided by the difference when ALL edges are removed (the largest structural effect): 0 = same as SC1, 1 = as bad as no graph."""
    relations = tuple(relations) if relations else tuple(model.gnn.layers[0].relations)
    y1 = _embeddings(model, x, rel_full, relations)
    y2 = _embeddings(model, x, rel_sc, relations)
    y0 = _embeddings(model, x, {k: np.zeros_like(np.asarray(v)) for k, v in rel_full.items()}, relations)
    n1 = max(np.linalg.norm(y1), 1e-12)
    d, dmax = np.linalg.norm(y2 - y1) / n1, np.linalg.norm(y0 - y1) / n1
    return dict(relative_l2=float(d), no_edges_relative_l2=float(dmax), share_of_max=float(d / dmax) if dmax > 0 else 0.0)


def input_sensitivity(model, x, rel: dict, scale: float = 1.1, relations=None) -> float:
    """Relative change of the FINAL model output when the input is multiplied by `scale`.  ~0 means the (untrained) model ignores its input,
    so output differences between graphs are not informative."""
    import torch
    from ..graph.relations import dense_to_edges
    relations = tuple(relations) if relations else tuple(model.gnn.layers[0].relations)
    ei, ew = {}, {}
    for name in relations:
        e, w = dense_to_edges(rel[name])
        ei[name], ew[name] = torch.from_numpy(e), torch.from_numpy(w).float()
    with torch.no_grad():
        a = model.eval()(torch.as_tensor(np.asarray(x)).float(), ei, ew).numpy()
        b = model.eval()(torch.as_tensor(np.asarray(x) * scale).float(), ei, ew).numpy()
    return float(np.linalg.norm(b - a) / max(np.linalg.norm(a), 1e-12))
