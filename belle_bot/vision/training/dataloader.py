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

    depth_image_bytes = np.frombuffer(data['depth'], dtype=np.uint8)
    x_depth_t = cv2.imdecode(depth_image_bytes, cv2.IMREAD_UNCHANGED)
    x_depth_t = cv2.resize(x_depth_t, (224, 224))
    x_depth_t = np.array(x_depth_t / 65565, dtype=np.float32)
    y_depth_t = x_depth_t.copy()

    latents = np.frombuffer(data['latents'], dtype=np.float32)
    latents = latents.reshape((4, 64, 64))
    # todo reshape the latents here

    # Depth masking in decoder
    if 'depth_mask' in data and apply_depth_mask:
        depth_mask = np.frombuffer(data['depth_mask'], dtype=np.uint8).reshape((512, 512))
        depth_mask = cv2.resize(depth_mask, x_depth_t.shape[:2])
        # depth_mask = jitter_depth_mask(depth_mask)
        x_depth_t[np.where(depth_mask == 0)] = 0  # mask out the input

    x_depth_t = np.expand_dims(x_depth_t, axis=0)
    y_depth_t = np.expand_dims(y_depth_t, axis=0)

    # bounding boxes
    bounding_boxes = np.frombuffer(data['bounding_boxes'], dtype=np.float32).reshape((300, 6))

    # Segmentation mask
    segmentation = np.frombuffer(data['segmentation_mask'], dtype=np.uint8)
    segmentation = segmentation.reshape((480, 640))
    segmentation = cv2.resize(segmentation, (448, 448), interpolation=cv2.INTER_NEAREST)
    segmentation = np.array(segmentation, dtype=np.int64)

    # Face detection/recognition
    faces = json.loads(data['faces'].decode("utf"))
    faces_bboxes = [np.frombuffer(base64.b64decode(face['bbox']), dtype=np.float32) for face in faces]
    faces_bboxes = np.stack(faces_bboxes) if faces_bboxes else np.zeros((0, 4), dtype=np.float32)
    faces_embeddings = [np.frombuffer(base64.b64decode(face['embedding']), dtype=np.float32) for face in faces]
    faces_embeddings = np.stack(faces_embeddings) if faces_embeddings else np.zeros((0, 512), dtype=np.float32)

    # TODO this normalisation should be done in the imputer
    faces_bboxes = faces_bboxes / 512

    return {
        "rgb": rgb,
        "latents": latents,
        "segmentation": segmentation,
        "bounding_boxes": bounding_boxes,
        "depth_input": x_depth_t,
        "depth": y_depth_t,
        "face_bboxes": faces_bboxes,
        "face_embeddings": faces_embeddings,
    }


def filter_has_faces(data):
    faces = json.loads(data['faces'].decode("utf"))
    return len(faces) > 0


def to_tensor(samples):
    joint = {}

    for sample in samples:
        for key, value in sample.items():
            if key not in joint: joint[key] = []
            joint[key].append(value)

    # Format for torch training
    joint['latents'] = torch.from_numpy(np.array(joint['latents']))
    joint['segmentation'] = torch.from_numpy(np.array(joint['segmentation']))
    joint['bounding_boxes'] = torch.from_numpy(np.array(joint['bounding_boxes']))
    joint['rgb'] = np.array(joint['rgb'])
    joint['depth'] = torch.from_numpy(np.array(joint['depth']))
    joint['depth_input'] = torch.from_numpy(np.array(joint['depth_input']))

    joint['face_bboxes'] = [torch.from_numpy(x) for x in joint['face_bboxes']]
    joint['face_embeddings'] = [torch.from_numpy(x) for x in joint['face_embeddings']]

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
        .select(filter_has_faces)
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
