from collections import deque

import numpy as np
import torch


class MetricLogger:
    def __init__(self, deque_length=10_000):
        self.deque_length = deque_length

        self.metrics = {}

    def __setitem__(self, key, value):
        self.metrics[key].append(value)

    def log(self, items: dict[str, float | torch.Tensor]):
        for key, value in items.items():
            if isinstance(value, torch.Tensor):
                value = value.item()

            if key not in self.metrics:
                self.metrics[key] = deque(maxlen=self.deque_length)

            self.metrics[key].append(value)

    def write_training_metrics(self, step):
        metrics = sorted(self.metrics.items(), key=lambda x: x[0])
        metrics = " ".join([f"{x[0]}: {np.mean(x[1]):5f}" for x in metrics])
        print(
            f"\rStep: {step}. {metrics} ",
            end=""
        )

    def write_validation_metrics(self, step):
        metrics = sorted(self.metrics.items(), key=lambda x: x[0])
        metrics = " ".join([f"{x[0]}: {np.mean(x[1]):5f}" for x in metrics])
        print(f"\rStep: {step}. {metrics} ")

    def empty(self):
        self.metrics.clear()