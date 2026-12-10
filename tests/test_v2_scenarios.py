import numpy as np, pytest
from semidec.v2.scenarios import (radio_mask, sc2_relations, cln_adjacent_pairs, sc3_relations, edge_coverage,
                                  decentralized_messages_per_layer, halo_messages_per_layer, nodes_without_incoming, union_adjacency)

def sym(n, edges, w=1.0):
    M = np.zeros((n, n))
    for i, j in edges: M[i, j] = M[j, i] = w
    return M

def test_radio_mask_hand():
    m = radio_mask(np.array([[0, 0], [0.05, 0], [0.3, 0]]), 0.1)
    assert m.tolist() == [[False, True, False], [True, False, False], [False, False, False]]
    with pytest.raises(ValueError): radio_mask(np.zeros((2, 2)), 0)

def test_sc2_keeps_only_edges_within_radio_range():
    P = np.array([[0, 0], [0.05, 0], [0.3, 0]])
    rel = {"a": sym(3, [(0, 1), (0, 2)])}
    out = sc2_relations(rel, P, 0.1)
    assert out["a"].tolist() == sym(3, [(0, 1)]).tolist()
    cov = edge_coverage(rel, out)["a"]
    assert (cov["total"], cov["kept"]) == (4, 2) and cov["share"] == pytest.approx(0.5)
    assert nodes_without_incoming(out) == 1                       # node 2 hears nobody

def test_cln_adjacency_and_sc3_drop_edges_between_non_adjacent_clns():
    a = np.array([0, 0, 1, 2])
    local = sym(4, [(0, 1), (1, 2), (2, 3)])                      # chain: CLN0 - CLN1 - CLN2
    pairs = cln_adjacent_pairs(local, a)
    assert pairs == {(0, 1), (1, 2)}                              # (0, 2) are NOT adjacent
    rel = {"local": local, "long": sym(4, [(0, 3), (1, 2)])}      # edge 0-3 joins CLN0 and CLN2
    out = sc3_relations(rel, a, pairs)
    assert out["local"].tolist() == local.tolist()                # local edges all survive
    assert out["long"].tolist() == sym(4, [(1, 2)]).tolist()      # the long-range edge between non-adjacent CLNs is lost
    assert edge_coverage(rel, out)["long"]["share"] == pytest.approx(0.5)

def test_sc3_with_every_pair_allowed_equals_sc1():
    a = np.array([0, 0, 1, 2]); rel = {"r": sym(4, [(0, 3), (1, 2), (0, 1)])}
    out = sc3_relations(rel, a, {(0, 1), (0, 2), (1, 2)})
    assert out["r"].tolist() == rel["r"].tolist()                  # full halo exchange = centralized graph

def test_message_counts_match_the_v1_hand_example():
    # path 0-1-2-3-4-5, CLNs [0,0,0,1,1,1]; relation 2 also joins 0-5 (as in tests/test_partitioned.py): 4 embeddings per layer
    rel = {"c": sym(6, [(i, i + 1) for i in range(5)]), "p": sym(6, [(0, 5), (2, 3)])}
    a = np.array([0, 0, 0, 1, 1, 1])
    assert halo_messages_per_layer(rel, a) == 4
    assert decentralized_messages_per_layer(rel) == 2 * 6          # 6 undirected edges after the union -> 12 directed
    assert int(union_adjacency(rel).sum()) == 12
