import torch

from . import model, loss, train
from .renderer import render_training_progress
from ..utils.models import TaskDefinition


def get_task_definition(device: torch.device):
    mdl = model.EmbeddingFaceDetector().to(device)

    return TaskDefinition(
        model=mdl,
        perform_step=train.perform_step,
        render=render_training_progress
    )
