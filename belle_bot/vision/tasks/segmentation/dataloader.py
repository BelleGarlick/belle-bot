import base64
import io
import json

import cv2
import numpy as np
import torch
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader

from belle_bot.vision.config import VisionEncoderTrainingConfig
from belle_bot.vision.tasks.utils.data import get_infinite_dataloader

# TODO have a way to choose what data gets loaded, we shoudln't need to have all the info in here
# todo mask out the depth mask
def extract_decoder_output(data, apply_depth_mask=True):
    rgb = np.array(Image.open(io.BytesIO(data['rgb'])))

    latents = np.frombuffer(data['latents'], dtype=np.float32)
    latents = latents.reshape((4, 64, 64))
    # todo reshape the latents here

    # Segmentation mask
    segmentation = np.frombuffer(data['segmentation_mask'], dtype=np.uint8)
    segmentation = segmentation.reshape((480, 640))
    segmentation = cv2.resize(segmentation, (512, 512), interpolation=cv2.INTER_NEAREST)
    segmentation = np.array(segmentation, dtype=np.int64)

    return {
        "rgb": rgb,
        "latents": latents,
        "segmentation": segmentation
    }


def to_tensor(samples):
    joint = {}

    for sample in samples:
        for key, value in sample.items():
            if key not in joint: joint[key] = []
            joint[key].append(value)

    # Format for torch training
    joint['latents'] = torch.from_numpy(np.array(joint['latents']))
    joint['segmentation'] = torch.from_numpy(np.array(joint['segmentation']))
    joint['rgb'] = np.array(joint['rgb'])

    return joint
