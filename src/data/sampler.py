from collections import defaultdict
import numpy as np
from torch.utils.data import Sampler


class BalancedPKSampler(Sampler):
    """
    Sample P identities per batch and K instances per identity.
    Supports optional max_instances_per_pid to prevent high-volume identities from dominating epochs.
    """

    def __init__(
        self,
        data_source,
        batch_size: int,
        num_instances: int,
        max_instances_per_pid: int | None = 32,
        pid_col: str = "person_id",
    ):
        self.data_source = data_source
        self.batch_size = int(batch_size)
        self.num_instances = int(num_instances)
        if self.batch_size % self.num_instances != 0:
            raise ValueError(f"batch_size ({batch_size}) must be divisible by num_instances ({num_instances})")
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.max_instances_per_pid = max_instances_per_pid
        self.index_dic = defaultdict(list)

        if hasattr(data_source, "pids_per_item"):
            for idx, pid in enumerate(data_source.pids_per_item):
                self.index_dic[int(pid)].append(idx)
        elif hasattr(data_source, "df"):
            for idx, row in data_source.df.iterrows():
                self.index_dic[int(row[pid_col])].append(idx)
        else:
            raise AttributeError("data_source must expose 'pids_per_item' or 'df'")

        self.pids = list(self.index_dic.keys())
        self.length = 0
        for pid in self.pids:
            num = len(self.index_dic[pid])
            if self.max_instances_per_pid is not None:
                num = min(num, self.max_instances_per_pid)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - (num % self.num_instances)

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = list(self.index_dic[pid])
            np.random.shuffle(idxs)
            if self.max_instances_per_pid is not None and len(idxs) > self.max_instances_per_pid:
                idxs = idxs[: self.max_instances_per_pid]
            if len(idxs) < self.num_instances:
                idxs = list(np.random.choice(idxs, size=self.num_instances, replace=True))
            batch_idxs_dict[pid] = list(idxs)

        avai_pids = list(self.index_dic.keys())
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = np.random.choice(avai_pids, self.num_pids_per_batch, replace=False)
            for pid in selected_pids:
                for _ in range(self.num_instances):
                    final_idxs.append(batch_idxs_dict[pid].pop(0))
                if len(batch_idxs_dict[pid]) < self.num_instances:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length


class HardVisualPKSampler(BalancedPKSampler):
    """
    Training-only PK sampler that pairs visually similar identities (computed solely from
    frozen visual centroids on the training split) so multimodal fusion focuses on resolving
    inter-class appearance ambiguity without any validation/test leakage.
    """

    def __init__(
        self,
        data_source,
        batch_size: int,
        num_instances: int,
        pid_centroids: dict[int, np.ndarray],
        max_instances_per_pid: int | None = 32,
        pid_col: str = "person_id",
        hard_pair_prob: float = 0.7,
        top_k_neighbors: int = 3,
    ):
        super().__init__(
            data_source=data_source,
            batch_size=batch_size,
            num_instances=num_instances,
            max_instances_per_pid=max_instances_per_pid,
            pid_col=pid_col,
        )
        self.hard_pair_prob = float(hard_pair_prob)
        self.top_k_neighbors = max(1, int(top_k_neighbors))

        # Precompute cosine-ordered neighbors per training PID
        pid_list = sorted(self.pids)
        vecs = []
        valid_vecs = True
        for p in pid_list:
            if p not in pid_centroids:
                valid_vecs = False
                break
            v = np.asarray(pid_centroids[p], dtype=np.float32)
            norm = float(np.linalg.norm(v))
            vecs.append(v / norm if norm > 1e-12 else v)

        self.neighbors_by_pid: dict[int, list[int]] = {}
        if valid_vecs and len(pid_list) >= 2:
            mat = np.stack(vecs, axis=0)
            sim = mat @ mat.T
            np.fill_diagonal(sim, -np.inf)
            for idx_p, pid in enumerate(pid_list):
                order = np.argsort(-sim[idx_p])
                self.neighbors_by_pid[pid] = [pid_list[int(j)] for j in order]
        else:
            for pid in pid_list:
                self.neighbors_by_pid[pid] = [p for p in pid_list if p != pid]

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = list(self.index_dic[pid])
            np.random.shuffle(idxs)
            if self.max_instances_per_pid is not None and len(idxs) > self.max_instances_per_pid:
                idxs = idxs[: self.max_instances_per_pid]
            if len(idxs) < self.num_instances:
                idxs = list(np.random.choice(idxs, size=self.num_instances, replace=True))
            batch_idxs_dict[pid] = list(idxs)

        avai_pids = list(self.index_dic.keys())
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            avai_set = set(avai_pids)
            anchor = int(np.random.choice(avai_pids))
            selected_pids = [anchor]
            avai_set.remove(anchor)

            while len(selected_pids) < self.num_pids_per_batch:
                cand_pool = [p for p in self.neighbors_by_pid.get(anchor, []) if p in avai_set]
                if cand_pool and np.random.random() < self.hard_pair_prob:
                    top_cands = cand_pool[: min(self.top_k_neighbors, len(cand_pool))]
                    nxt = int(np.random.choice(top_cands))
                else:
                    nxt = int(np.random.choice(list(avai_set)))
                selected_pids.append(nxt)
                avai_set.remove(nxt)

            for pid in selected_pids:
                for _ in range(self.num_instances):
                    final_idxs.append(batch_idxs_dict[pid].pop(0))
                if len(batch_idxs_dict[pid]) < self.num_instances:
                    avai_pids.remove(pid)

        return iter(final_idxs)
