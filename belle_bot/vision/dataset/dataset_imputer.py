import io
import base64
import json
import random

import cv2
import opensimplex

import multiprocessing as mp
from functools import partial
import webdataset as wds
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis
from tqdm import tqdm

from belle_bot.utils.cli import clpy
from ultralytics import YOLO

from belle_bot.vision.config import VisionEncoderDatasetImputerConfig
from belle_bot.vision.tasks import encoder


config = clpy.parse_cli_args(VisionEncoderDatasetImputerConfig())
clpy.print_values(config)


YOLO_FAMILY = "yolo26l"
DETECTION_YOLO = YOLO(f"{YOLO_FAMILY}.pt")
SEGMENTATION_YOLO = YOLO(f"{YOLO_FAMILY}-sem.pt")

app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(512, 512))


# TODO
#  make it so we can choose what gets imputed
#  add augmentations to this
#  add jittering


def impute_dataset(config):
    dataset = wds.WebDataset(config.input_path)
    masks = create_masks(config)

    with (
        wds.ShardWriter(config.output_path, maxcount=config.max_partition_size) as writer
    ):
        for i, item in enumerate(tqdm(dataset, total=5_000)):
            if i > 5_000:
                break

            main_image_bytes = io.BytesIO(item['rgb'])
            raw_main_image = np.array(Image.open(main_image_bytes))

            soft_labels = detect_objects(raw_main_image)
            seg_mask = compute_seg_mask(raw_main_image)

            # get the mask
            mask_idx = random.randint(0, len(masks) - 1)
            mask = masks[mask_idx]

            # Randomly rotate the mask
            rotation_k = random.randint(0, 3)
            mask = np.rot90(mask, k=rotation_k)

            im_512 = cv2.resize(raw_main_image, (512, 512))
            faces = app.get(im_512, det_metric=0.3)

            # todo scale the faces since atm it's squished into 512
            # todo eventually work towards creating a golden set of labelled images which we override labels from

            # Get the latent for the file
            rgb_tensor = cv2.resize(raw_main_image, (512, 512))
            rgb_tensor = np.expand_dims(rgb_tensor, 0).transpose(0, 3, 1, 2)
            latents = encoder.inference.encode_batch(rgb_tensor)

            writer.write({
                **item,
                "latents": latents.tobytes(),
                "bounding_boxes": soft_labels.tobytes(),
                "segmentation_mask": seg_mask.tobytes(),
                "depth_mask": mask.tobytes(),
                "faces": json.dumps([
                    {
                        "bbox": base64.encodebytes(face['bbox'].tobytes()).decode("utf8"),
                        "embedding": base64.encodebytes(face['embedding'].tobytes()).decode("utf8"),
                    }
                    for face in faces
                ])
            })


def detect_objects(raw_rgb_image):
    """Runs the inference and processes the results."""
    response = DETECTION_YOLO.predict(
        raw_rgb_image,
        conf=0.000,
        iou=1.0,
        max_det=300,
        verbose=False
    )[0]
    boxes = response.boxes.data.cpu().numpy()

    # rescale the boxes so it's relative to the input image size
    return np.hstack((
        boxes[:, 0:1] / response.orig_shape[1],
        boxes[:, 1:2] / response.orig_shape[0],
        boxes[:, 2:3] / response.orig_shape[1],
        boxes[:, 3:4] / response.orig_shape[0],
        boxes[:, 4:]
    ))


def compute_seg_mask(raw_rgb_image):
    response = SEGMENTATION_YOLO(raw_rgb_image, verbose=False)[0]
    return response.semantic_mask.data.cpu().numpy()


def generate_single_mask(idx, size):
    gen = opensimplex.OpenSimplex(seed=idx)
    x_idxs = np.arange(size)
    y_idxs = np.arange(size)

    low_freq = gen.noise2array(x=x_idxs / 200,
                               y=y_idxs / 200) * 0.8
    high_freq = gen.noise2array(x=size + x_idxs / 30,
                                y=size + y_idxs / 30) * 0.2

    total_noise = ((low_freq + high_freq) + 1) / 2
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[total_noise > 0.65] = 1
    return mask


def create_masks(config: VisionEncoderDatasetImputerConfig):
    if not config.mask:
        return None

    print(f"Generating {config.mask.count} masks using {mp.cpu_count()} processes...")

    with mp.Pool(processes=mp.cpu_count()) as pool:
        func = partial(generate_single_mask, size=config.mask.size)
        masks = list(tqdm(pool.imap(func, range(config.mask.count)), total=config.mask.count, desc="Generating masks"))

    print("Finished generating masks")

    return np.array(masks, dtype=np.uint8)



if __name__ == "__main__":
    impute_dataset(config)
    print("Done!")
