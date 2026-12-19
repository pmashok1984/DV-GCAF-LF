"""
Propagation baselines for Paper 3, trained on exactly the same folds and batches as DV-GCAF.

  BiGCN        Bian et al. (2020): top-down and bottom-up GCN with root-feature enhancement.
  TDRvNN       Ma et al. (2018): top-down recursive network with GRU units, max-pooling over nodes.

Both are tuned with the same W-MVO search budget as DV-GCAF (search.py --variant bigcn / rvnn).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 4


def node_features(bt, emb):
    B, N, mask = bt["B"], bt["N"], bt["mask"]
    x = emb(bt["words"], bt["offsets"], per_sample_weights=bt["counts"])
    h = x.new_zeros(B, N, x.size(-1))
    h[mask] = x
    return h, mask


class GCNLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W = nn.Linear(d_in, d_out)

    def forward(self, h, adj, mask):
        eye = torch.eye(adj.size(1), device=adj.device).unsqueeze(0)
        A = (adj + eye) * mask.unsqueeze(1).float() * mask.unsqueeze(2).float()
        deg = A.sum(-1).clamp(min=1)
        A = A / deg.sqrt().unsqueeze(-1) / deg.sqrt().unsqueeze(1)           # D^-1/2 (A+I) D^-1/2
        return A @ self.W(h)


class BiGCN(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        from dvgcaf import VOCAB
        self.emb = nn.EmbeddingBag(VOCAB, d, mode="sum")
        self.td1, self.td2 = GCNLayer(d, d), GCNLayer(2 * d, d)
        self.bu1, self.bu2 = GCNLayer(d, d), GCNLayer(2 * d, d)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(4 * d, N_CLASSES)

    def branch(self, l1, l2, h, adj, mask):
        root = h[:, :1]
        h1 = l1(h, adj, mask)
        h1c = torch.cat([F.relu(h1), root.expand_as(h1)], -1)                  # root enhancement
        h2 = F.relu(l2(self.drop(h1c), adj, mask))
        h2c = torch.cat([h2, h1[:, :1].expand_as(h2)], -1)
        m = mask.unsqueeze(-1).float()
        return (h2c * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, bt):
        h, mask = node_features(bt, self.emb)
        td = bt["td"]
        z = torch.cat([self.branch(self.td1, self.td2, h, td, mask),
                       self.branch(self.bu1, self.bu2, h, td.transpose(1, 2), mask)], -1)
        return self.out(self.drop(z))


class TDRvNN(nn.Module):
    """h_j = GRU(x_j, h_parent(j)); nodes are visited in post order (parents come first)."""
    def __init__(self, d, drop):
        super().__init__()
        from dvgcaf import VOCAB
        self.emb = nn.EmbeddingBag(VOCAB, d, mode="sum")
        self.cell = nn.GRUCell(d, d)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(d, N_CLASSES)

    def forward(self, bt):
        x, mask = node_features(bt, self.emb)
        B, N, d = x.shape
        parent = bt["parent"]
        states = [self.cell(x[:, 0], x.new_zeros(B, d))]
        for k in range(1, N):
            p = parent[:, k].clamp(max=k - 1)                                 # a parent after the child -> earlier node
            hp = torch.stack(states, 1)[torch.arange(B, device=x.device), p]
            states.append(self.cell(x[:, k], hp))
        H = torch.stack(states, 1).masked_fill(~mask.unsqueeze(-1), -1e9)
        return self.out(self.drop(H.max(1).values))
