"""Relation-specific mean aggregation for a graph with a declared type schema."""
from torch import nn
from torch_geometric.nn import SAGEConv


class HetSAGE(nn.Module):
    def __init__(self, input_widths, edge_types, hidden=32):
        super().__init__()
        self.projections = nn.ModuleDict({t: nn.Linear(w, hidden) for t,w in input_widths.items()})
        self.roots = nn.ModuleDict({t: nn.Linear(hidden, hidden) for t in input_widths})
        self.edge_types = tuple(edge_types)
        self.convs = nn.ModuleList(SAGEConv((hidden, hidden), hidden, aggr="mean",
                                             root_weight=False, bias=False) for _ in self.edge_types)

    def forward(self, features, edges):
        """Missing relation/type in a snapshot is allowed; unknown schema needs explicit registration."""
        unknown = set(edges).difference(self.edge_types)
        if unknown:
            raise ValueError(f"unregistered relations: {unknown}")
        h = {kind: self.projections[kind](x) for kind,x in features.items()}
        out = {kind: self.roots[kind](x) for kind,x in h.items()}
        for relation, layer in zip(self.edge_types, self.convs):
            if relation in edges:
                src, _, dst = relation
                out[dst] = out[dst] + layer((h[src], h[dst]), edges[relation])
        return {kind: x.relu() for kind,x in out.items()}
