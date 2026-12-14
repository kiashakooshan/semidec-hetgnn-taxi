"""A shared temporal encoder with optional dynamic vehicle-to-zone aggregation."""
import torch
from torch import nn
from .hetsage import HetSAGE

KINDS = ("taxi", "bike", "bus")
HISTORY = 8
SCALE = 30.0


class FleetDemand(nn.Module):
    def __init__(self, km, use_graph):
        super().__init__()
        self.use_graph = use_graph
        width = 16
        self.embed = nn.Linear(4, width)
        self.pos = nn.Parameter(torch.randn(HISTORY, width) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(width, 2, 32, dropout=0, batch_first=True)
        if use_graph:
            relations = [(kind, "idle_in", "zone") for kind in KINDS]
            relations.append(("zone", "near", "zone"))
            self.graph = HetSAGE({"zone": width + 3, **dict.fromkeys(KINDS, 1)}, relations, width)
            distance = torch.as_tensor(km, dtype=torch.float32).clone()
            distance.fill_diagonal_(float("inf"))
            self.register_buffer("neighbors", distance.argsort(dim=1)[:, :3])
        self.readout = nn.Linear(width, 1)

    def spatial(self, encoded, idle_zone, types):
        batch, zones, _ = encoded.shape
        offset = torch.arange(batch)[:, None] * zones
        near = (self.neighbors[None] + offset[:, :, None]).flatten()
        dest = torch.arange(batch * zones).repeat_interleave(self.neighbors.shape[1])
        edges = {("zone", "near", "zone"): torch.stack([near, dest])}
        features = {}
        counts = []
        for i, kind in enumerate(KINDS):
            # A busy vehicle has no idle edge. Its future destination is hidden.
            mask = (types == i) & (idle_zone >= 0)
            targets = (idle_zone + offset)[mask]
            source = torch.arange(len(targets))
            edges[kind, "idle_in", "zone"] = torch.stack([source, targets])
            features[kind] = torch.ones(len(targets), 1)
            counts.append(torch.bincount(targets, minlength=batch * zones))
        supply = torch.stack(counts, dim=1).float() / SCALE
        features["zone"] = torch.cat([encoded.flatten(0, 1), supply], dim=1)
        return encoded + self.graph(features, edges)["zone"].reshape_as(encoded)

    @torch.no_grad()
    def cache_messages(self):
        """CPU inference only. Within a type all idle vehicles have feature 1."""
        if self.training or not self.use_graph:
            raise ValueError("Load and freeze a hybrid model before caching")
        messages = []
        for kind, conv in zip(KINDS, self.graph.convs):
            value = self.graph.projections[kind](torch.ones(1, 1))
            messages.append(conv.lin_l(value))
        self.register_buffer("cached", torch.cat(messages), persistent=False)

    def compact_spatial(self, encoded, idle_zone, types):
        # Collapse the mean of identical source features into a presence test.
        # Keep multiplicities in zone features and update them every round.
        batch, zones, _ = encoded.shape
        index = (torch.arange(batch)[:, None] * zones + idle_zone) * len(KINDS) + types
        counts = torch.bincount(index[idle_zone >= 0], minlength=batch*zones*len(KINDS))
        counts = counts.reshape(batch, zones, len(KINDS))
        x = torch.cat([encoded, counts.float() / SCALE], dim=-1)
        zone = self.graph.projections["zone"](x)
        result = self.graph.roots["zone"](zone)
        for i, value in enumerate(self.cached):
            result = result + (counts[:, :, i:i+1] > 0) * value
        nearby = zone[:, self.neighbors].mean(dim=2)
        result = result + self.graph.convs[-1].lin_l(nearby)
        return encoded + result.relu()

    def forward(self, history, idle_zone, types):
        batch, zones = history.shape[:2]
        seq = self.embed(history.flatten(0, 1)) + self.pos
        encoded = self.encoder(seq)[:, -1].reshape(batch, zones, -1)
        if self.use_graph:
            if not self.training and hasattr(self, "cached"):
                encoded = self.compact_spatial(encoded, idle_zone, types)
            else:
                encoded = self.spatial(encoded, idle_zone, types)
        return self.readout(encoded).squeeze(-1)
