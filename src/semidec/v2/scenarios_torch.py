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
