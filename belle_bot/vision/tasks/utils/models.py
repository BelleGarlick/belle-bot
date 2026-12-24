from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn

from belle_bot.vision.config import VisionEncoderTrainingConfig


@dataclass
class TaskDefinition:

    model: nn.Module

    perform_step: Callable[[VisualCortexStepArgs], dict[str, torch.Tensor]]

    render: Callable[[VisualCortexStepArgs], dict[str, torch.Tensor]] | None

    extract_training_data: Callable

    extract_testing_data: Callable

    to_tensor: Callable


@dataclass
class VisualCortexStepArgs:

    config: VisionEncoderTrainingConfig

    batch: Any

    model: nn.Module

    device: torch.device

    percentage_complete: float
