import torch

from .dataloader import extract_decoder_output, to_tensor
from . import model, loss, train
from .renderer import render_training_progress
from ..utils.models import TaskDefinition


def get_task_definition(device: torch.device):
    """
    This function is used to get task definition for training the bounding box
    detection task of the visual cortex

    :param config: The training config
    :param device: The device being used
    :return: The decoder config
    """
    mdl = model.VisualCortexSegmentationDecoder(latent_dim=16384).to(device)

    return TaskDefinition(
        model=mdl,
        perform_step=train.perform_step,
        render=render_training_progress,
        extract_training_data=extract_decoder_output,
        extract_testing_data=extract_decoder_output,
        to_tensor=to_tensor
    )
