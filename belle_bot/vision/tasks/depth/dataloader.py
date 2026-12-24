import io

import cv2
import numpy as np
import torch
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader

from belle_bot.vision.config import VisionEncoderTrainingConfig
from belle_bot.vision.tasks.utils.data import get_infinite_dataloader


def extract_decoder_output(data, apply_depth_mask=True):
    rgb = np.array(Image.open(io.BytesIO(data['rgb'])))

    depth_image_bytes = np.frombuffer(data['depth'], dtype=np.uint8)
    x_depth_t = cv2.imdecode(depth_image_bytes, cv2.IMREAD_UNCHANGED)
    x_depth_t = cv2.resize(x_depth_t, (256, 256))
    x_depth_t = np.array(x_depth_t / 65565, dtype=np.float32)
    y_depth_t = x_depth_t.copy()

    latents = np.frombuffer(data['latents'], dtype=np.float32)
    latents = latents.reshape((4, 64, 64))

    # Depth masking in decoder
    if 'depth_mask' in data and apply_depth_mask:
        depth_mask = np.frombuffer(data['depth_mask'], dtype=np.uint8).reshape((256, 256))
        depth_mask = cv2.resize(depth_mask, x_depth_t.shape[:2])
        x_depth_t[np.where(depth_mask == 0)] = 0  # mask out the input

    x_depth_t = np.expand_dims(x_depth_t, axis=0)
    y_depth_t = np.expand_dims(y_depth_t, axis=0)

    return {
        "rgb": rgb,
        "latents": latents,
        "depth_input": x_depth_t,
        "depth": y_depth_t,
    }


def to_tensor(samples):
    joint = {}

    for sample in samples:
        for key, value in sample.items():
            if key not in joint: joint[key] = []
            joint[key].append(value)

    # Format for torch training
    joint['latents'] = torch.from_numpy(np.array(joint['latents']))
    joint['rgb'] = np.array(joint['rgb'])
    joint['depth'] = torch.from_numpy(np.array(joint['depth']))
    joint['depth_input'] = torch.from_numpy(np.array(joint['depth_input']))

    return joint


def extract_decoder_output_train(data):
    # todo process this into dicts for everything to read
    return extract_decoder_output(data, apply_depth_mask=True)


def extract_decoder_output_eval(data):
    return extract_decoder_output(data, apply_depth_mask=False)


def load_dataset(config: VisionEncoderTrainingConfig, device):
    train_dataset = (
        wds.WebDataset(config.training_path, resampled=True)
        .shuffle(10000)
        .map(extract_decoder_output_train)
        .batched(config.mini_batch_size, collation_fn=to_tensor)
    )

    test_dataset = (
        wds.WebDataset(config.testing_path, resampled=True)
        .map(extract_decoder_output_eval)
        .batched(config.mini_batch_size, collation_fn=to_tensor)
    )

    # Convert to pytorch dataloader
    pin_memory = device.type != 'mps'
    train_dataset = get_infinite_dataloader(
        DataLoader(train_dataset, batch_size=None, pin_memory=pin_memory))
    test_dataset = get_infinite_dataloader(
        DataLoader(test_dataset, batch_size=None, pin_memory=pin_memory))

    return train_dataset, test_dataset
