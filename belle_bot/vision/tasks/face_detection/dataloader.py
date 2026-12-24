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

    # Face detection/recognition
    faces = json.loads(data['faces'].decode("utf"))
    faces_bboxes = [np.frombuffer(base64.b64decode(face['bbox']), dtype=np.float32) for face in faces]
    faces_bboxes = np.stack(faces_bboxes) if faces_bboxes else np.zeros((0, 4), dtype=np.float32)

    return {
        "rgb": rgb,
        "latents": latents,
        "face_bboxes": faces_bboxes,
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

    joint['face_bboxes'] = [torch.from_numpy(x) for x in joint['face_bboxes']]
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
