import pytest
import numpy as np
from semidec.graph.neighborhood import build_adj
from semidec.partition.assignment import (cross_edge_count, grid_assignment, boundary_nodes,
                                          shared_region, adaptive_reassign_pair,
                                          adaptive_assignment_all_pairs, refine_assignment, load_balance)

def test_cross_edges_and_boundary_hand_graph():
    # 0-1-2-3 path, CLN: [0,0,1,1] -> exactly one cross edge (1,2)
    adj = build_adj(4, [(0,1),(1,2),(2,3)])
    a = np.array([0,0,1,1])
    assert cross_edge_count(adj, a) == 1
    assert boundary_nodes(adj, a) == {1,2}
    assert shared_region(adj, a, 0, 1, hops=0) == {1,2}
    assert shared_region(adj, a, 0, 1, hops=1) == {0,1,2,3}

def test_grid_assignment():
    # bounding box 0..9 -> cell boundary at 4.5 in both axes; label = row*n_cols + col
    pos = np.array([[0,0],[9,0],[0,9],[9,9],[4.4,4.4],[4.6,4.6]], float)
    g = grid_assignment(pos, 2, 2)
    assert [int(x) for x in g] == [0,1,2,3,0,3]

def _two_blobs():
    # blob L: x in {0,1,2,3}, blob R: x in {5,6,7,8}; y in {0,1}.  proximity edges (dist<=1) inside blobs,
    # plus two bridges across the gap (3->5).  Intra-blob edges have length 1, bridges length 2.
    xs = [0,1,2,3,5,6,7,8]
    pos, idx = [], {}
    for x in xs:
        for y in (0,1):
            idx[(x,y)] = len(pos); pos.append((x,y))
    edges = []
    for (x,y),i in idx.items():
        for (x2,y2),j in idx.items():
            if i<j and abs(x-x2)+abs(y-y2)==1 and not (x==3 and x2==5) and not (x==5 and x2==3):
                edges.append((i,j))
    edges += [(idx[(3,0)],idx[(5,0)]), (idx[(3,1)],idx[(5,1)])]
    return np.array(pos,float), build_adj(len(pos), edges), idx

def test_adaptive_moves_misplaced_column_and_reduces_cut():
    pos, adj, idx = _two_blobs()
    # coverage line at x=5.5  -> column x=5 wrongly sits with blob L's CLN (0), rest of R is CLN 1
    assign = np.array([0 if p[0] < 5.5 else 1 for p in pos])
    before = cross_edge_count(adj, assign)
    res = adaptive_reassign_pair(adj, pos, assign, 0, 1, hops=1, seed=0)
    after = cross_edge_count(adj, res.assignment)
    assert before == 2          # (5,y)-(6,y) for y=0,1
    assert after == 2           # now the two bridges (3,y)-(5,y)
    # nodes outside the shared region never move
    outside = [i for i in range(len(pos)) if i not in res.region]
    assert np.array_equal(res.assignment[outside], assign[outside])
    # column x=5 moved to CLN 1 (blob R), blob L stays in CLN 0
    assert res.assignment[idx[(5,0)]] == 1 and res.assignment[idx[(3,0)]] == 0

def test_adaptive_is_deterministic_and_total():
    pos, adj, _ = _two_blobs()
    assign = np.array([0 if p[0] < 5.5 else 1 for p in pos])
    r1 = adaptive_assignment_all_pairs(adj, pos, assign, hops=1, seed=3)
    r2 = adaptive_assignment_all_pairs(adj, pos, assign, hops=1, seed=3)
    assert np.array_equal(r1, r2)
    assert set(np.unique(r1)) <= {0,1} and len(r1) == len(pos)


def test_refine_fixes_a_misassigned_node_two_triangles_and_a_bridge():
    adj = build_adj(6, [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)])
    a = np.array([0, 0, 0, 0, 1, 1])                     # node 3 belongs with 4 and 5
    assert cross_edge_count(adj, a) == 2
    r = refine_assignment(adj, a)
    assert r.tolist() == [0, 0, 0, 1, 1, 1] and cross_edge_count(adj, r) == 1

def test_refine_never_increases_cut_and_respects_balance():
    n = 12
    adj = build_adj(n, [(i, (i + 1) % n) for i in range(n)])          # ring
    a = np.array([i % 2 for i in range(n)])                            # alternating labels: cut = 12
    r = refine_assignment(adj, a, max_imbalance=1.5)
    assert cross_edge_count(adj, r) < cross_edge_count(adj, a) == 12
    c = np.bincount(r)
    assert c.max() <= int(np.ceil(1.5 * n / 2)) and c.min() >= int(np.floor(n / 2 / 1.5))
    assert np.array_equal(refine_assignment(adj, a, 1.5), r)           # deterministic

def test_refine_balance_constraint_hand_checked():
    adj = build_adj(4, [(0, 1), (0, 2), (0, 3)])                       # star: node 0 is the hub, alone in CLN 0
    a = np.array([0, 1, 1, 1])                                          # cut = 3
    # imbalance 1.0: cap = 2 per CLN.  The hub cannot join CLN 1 (it would hold 4), but leaf 1 may join the hub (2+2); leaf 2 then
    # would make CLN 0 hold 3 > cap, so it stays.  Result [0,0,1,1], cut 2.
    r = refine_assignment(adj, a, max_imbalance=1.0)
    assert r.tolist() == [0, 0, 1, 1] and cross_edge_count(adj, r) == 2
    # imbalance 4.0: leaves 1 and 2 join the hub, but node 3 must stay: CLN 1 may never become empty.  Result [0,0,0,1], cut 1.
    r = refine_assignment(adj, a, max_imbalance=4.0)
    assert r.tolist() == [0, 0, 0, 1] and np.bincount(r).min() >= 1 and cross_edge_count(adj, r) == 1

def test_load_balance_hand():
    assert load_balance(np.array([0, 0, 0, 1])) == pytest.approx(1.5)
    assert load_balance(np.array([0, 2, 2, 0])) == pytest.approx(1.0)               # label 1 empty -> ignored
