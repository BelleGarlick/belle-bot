import torch

from . import model, loss, train
from .renderer import render_training_progress
from ..utils.models import TaskDefinition
from .dataloader import extract_decoder_output, to_tensor


def get_task_definition(device: torch.device):
    mdl = model.EmbeddingFaceDetector().to(device)

    return TaskDefinition(
        model=mdl,
        perform_step=train.perform_step,
        render=render_training_progress,
        extract_training_data=extract_decoder_output,
        extract_testing_data=extract_decoder_output,
        to_tensor=to_tensor
    )
