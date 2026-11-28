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
