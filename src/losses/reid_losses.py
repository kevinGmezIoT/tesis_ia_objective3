import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLabelSmooth(nn.Module):
    def __init__(self, num_classes: int, epsilon: float = 0.1):
        super().__init__()
        self.num_classes = int(num_classes)
        self.epsilon = float(epsilon)
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = self.logsoftmax(inputs)
        one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1.0)
        targets_smooth = (1.0 - self.epsilon) * one_hot + self.epsilon / float(self.num_classes)
        return (-targets_smooth * log_probs).mean(dim=0).sum()


def _pairwise_dist(x: torch.Tensor) -> torch.Tensor:
    # Execute distance matrix in fp32 for stability under AMP
    xf = x.float()
    sq = torch.pow(xf, 2).sum(dim=1, keepdim=True)
    dist2 = sq + sq.t() - 2.0 * torch.matmul(xf, xf.t())
    return torch.sqrt(dist2.clamp(min=1e-12))


class BatchAllTripletLoss(nn.Module):
    """
    Batch-All (Separate) Triplet Loss averaged over active violating triplets.
    Prevents representation collapse when training 3D gait networks from scratch.
    """

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = float(margin)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist = _pairwise_dist(embeddings)
        n = embeddings.size(0)
        same_id = labels.unsqueeze(0) == labels.unsqueeze(1)
        not_self = ~torch.eye(n, dtype=torch.bool, device=embeddings.device)
        pos_mask = same_id & not_self
        neg_mask = ~same_id

        # dist[a, p] - dist[a, n] + margin
        loss_mat = dist.unsqueeze(2) - dist.unsqueeze(1) + self.margin
        valid_mask = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)
        loss_mat = loss_mat * valid_mask.float()
        violating = F.relu(loss_mat)
        num_active = (violating > 1e-12).float().sum()
        if num_active > 0:
            return violating.sum() / num_active
        return violating.sum() * 0.0


class SeparatePartTripletLoss(nn.Module):
    """
    Applies Batch-All Triplet Loss independently across each GaitGL spatial pyramid bin
    (parts: [B, M, D]) and averages across bins.
    """

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = float(margin)
        self.base = BatchAllTripletLoss(margin=margin)

    def forward(self, part_embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # part_embeddings: [B, M, D]
        part_embeddings = F.normalize(part_embeddings, p=2, dim=-1)
        m = part_embeddings.size(1)
        losses = [self.base(part_embeddings[:, idx, :], labels) for idx in range(m)]
        return torch.stack(losses).mean()


class BatchHardTripletLoss(nn.Module):
    """
    Batch-Hard Triplet Loss (matching OE2) for multimodal teacher fine-tuning.
    """

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = float(margin)
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dist = _pairwise_dist(inputs)
        n = inputs.size(0)
        same_id = targets.unsqueeze(0) == targets.unsqueeze(1)
        not_self = ~torch.eye(n, dtype=torch.bool, device=inputs.device)
        pos_mask = same_id & not_self
        neg_mask = ~same_id

        dist_ap = []
        dist_an = []
        for i in range(n):
            p_dists = dist[i][pos_mask[i]]
            if p_dists.numel() == 0:
                p_dists = dist[i][same_id[i]]
            dist_ap.append(p_dists.max().unsqueeze(0))

            n_dists = dist[i][neg_mask[i]]
            if n_dists.numel() > 0:
                dist_an.append(n_dists.min().unsqueeze(0))
            else:
                dist_an.append((dist_ap[-1] + self.margin))

        ap = torch.cat(dist_ap)
        an = torch.cat(dist_an)
        y = torch.ones_like(an)
        return self.ranking_loss(an, ap, y)
