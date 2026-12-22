import base64
import io
import json
from functools import partial
from pathlib import Path
from typing import Literal

import random

import cv2
import numpy as np
import opensimplex
import webdataset as wds
from PIL import Image
from insightface.app import FaceAnalysis
import multiprocessing as mp
from tqdm import tqdm
from ultralytics import YOLO

from belle_bot.utils.cli import clpy
from belle_bot.vision.config import VisionEncoderDatasetCreationConfig
from belle_bot.vision.tasks import encoder
from houston.client.py import replays

# TODO
#  choose a different aspect ratio rather than making everything square
#  upload the dataset to houston once done
#  remove the downsampling from in here and just do the downsampler

config = clpy.parse_cli_args(VisionEncoderDatasetCreationConfig())
clpy.print_values(config)

YOLO_FAMILY = "yolo26l"
DETECTION_YOLO = YOLO(f"{YOLO_FAMILY}.pt")
SEGMENTATION_YOLO = YOLO(f"{YOLO_FAMILY}-sem.pt")

app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(512, 512))


def get_replay_ids(subset: Literal["train", "test"] | None):
    filter = ["dataset/vision/encoder"]
    if subset:
        filter += [subset]

    replay_ids = replays.query_replays(
        config.houston,
        page=0,
        tags=filter
    )['replays']

    return sorted([x["replay_id"] for x in replay_ids[:1]])


def create_dataset(shuffle=True):
    replay_ids = get_replay_ids(config.subset)

    # todo at somepoint this may cause memory to grow too large.
    #  at which point we will need to create numerous dataset files
    #  and then in a second step shuffle items from them around and keep mixing them all up

    all_items = []

    skipped_frames = 0
    for replay_idx, replay_id in enumerate(replay_ids):
        replay_file = replays.get_replay_file(config.houston, replay_id)
        lines = replay_file.split("\n")

        frame_idx = 0
        for lidx, line in enumerate(lines):
            print(f"\r{config.subset} Reading {replay_idx + 1} ({lidx})/{len(replay_ids)} {replay_id}", end="")

            split_tokens = line.split(",")
            if len(split_tokens) < 3:
                continue

            stream = split_tokens[0]
            timestamp = float(split_tokens[1])
            data = json.loads(",".join(split_tokens[2:]))

            if stream == "sensors/camera":
                key = f"{replay_id}/{frame_idx}"

                all_items.append({
                    "key": key,
                    "replay_id": replay_id,
                    "timestamp": timestamp,
                    "rgb": data['rgb'],
                    "depth": data['depth'],
                })

                frame_idx += 1

    print(
        f"\n{config.subset} Total items collected: {len(all_items)} (skipped {skipped_frames}). {'Shuffling...' if shuffle else ''}")
    if shuffle:
        random.shuffle(all_items)

    writers = {}

    if config.segmentation:
        (Path(config.path) / "segmentation").mkdir(parents=True, exist_ok=True)
        writers['segmentation'] = wds.ShardWriter(
            str(Path(config.path) / "segmentation/%06d.tar"),
            maxcount=config.max_partition_size,
            maxsize=5e9
        )

    if config.object_detection:
        (Path(config.path) / "object_detection").mkdir(parents=True, exist_ok=True)
        writers['object_detection'] = wds.ShardWriter(
            str(Path(config.path) / "object_detection/%06d.tar"),
            maxcount=config.max_partition_size,
            maxsize=5e9
        )

    if config.face_detection:
        (Path(config.path) / "face_detection").mkdir(parents=True, exist_ok=True)
        writers['face_detection'] = wds.ShardWriter(
            str(Path(config.path) / "face_detection/%06d.tar"),
            maxcount=config.max_partition_size,
            maxsize=5e9
        )

    if config.face_recognition:
        (Path(config.path) / "face_recognition").mkdir(parents=True, exist_ok=True)
        writers['face_recognition'] = wds.ShardWriter(
            str(Path(config.path) / "face_recognition/%06d.tar"),
            maxcount=config.max_partition_size,
            maxsize=5e9
        )

    if config.depth:
        (Path(config.path) / "depth").mkdir(parents=True, exist_ok=True)
        writers['depth'] = wds.ShardWriter(
            str(Path(config.path) / "depth/%06d.tar"),
            maxcount=config.max_partition_size,
            maxsize=5e9
        )

    if config.depth:
        masks = create_masks(config)

    for item_count, item in enumerate(tqdm(all_items)):
        try:
            rgb_bytes = base64.b64decode(item['rgb'])
            depth_bytes = base64.b64decode(item['depth'])
        except Exception:
            rgb_bytes = item['rgb']
            depth_bytes = item['depth']

        raw_main_image = np.array(Image.open(io.BytesIO(rgb_bytes)))

        # Get the latent for the file
        rgb_tensor = cv2.resize(raw_main_image, (512, 512))
        rgb_tensor = np.expand_dims(rgb_tensor, 0).transpose(0, 3, 1, 2)
        latents = encoder.inference.encode_batch(rgb_tensor)

        common = {
            "__key__": f"{item_count}",
            "rgb": rgb_bytes,
            "frame_id": item['key'],
            "latents": latents.tobytes(),
            "replay_id": item['replay_id'],
            "timestamp": str(item['timestamp']),
        }

        if config.segmentation:
            seg_mask = compute_seg_mask(raw_main_image)
            writers['segmentation'].write({
                **common,
                "segmentation_mask": seg_mask.tobytes(),
            })

        if config.object_detection:
            soft_labels = detect_objects(raw_main_image)
            writers['object_detection'].write({
                **common,
                "bounding_boxes": soft_labels.tobytes(),
            })

        if config.depth:
            # get the mask
            mask_idx = random.randint(0, len(masks) - 1)
            mask = masks[mask_idx]

            # Randomly rotate the mask
            rotation_k = random.randint(0, 3)
            mask = np.rot90(mask, k=rotation_k)

            writers['depth'].write({
                **common,
                "depth": depth_bytes.tobytes(),
                "depth_mask": mask.tobytes(),
            })

        if config.face_detection or config.face_recognition:
            im_512 = cv2.resize(raw_main_image, (512, 512))
            faces = app.get(im_512, det_metric=0.3)

            if config.face_detection and faces:
                boxes = [x['bbox'] / 512 for x in faces]
                writers['face_detection'].write({
                    **common,
                    "faces": json.dumps([base64.encodebytes(box.tobytes()).decode("utf8") for box in boxes])
                })

            if config.face_recognition and faces:
                for face_idx, face in enumerate(faces):
                    bbox = face['bbox'] / 512
                    bbox = bbox * np.array(raw_main_image.shape[:2] + raw_main_image.shape[:2])[::-1]

                    cropped_face = raw_main_image[int(bbox[1])-1:int(bbox[3])+1, int(bbox[0])-1:int(bbox[2])+1]

                    # we need to crop the images here to get the specific parts
                    writers['face_recognition'].write({
                        **common,
                        "__key__": f"{item_count}-{face_idx}",
                        "face": cropped_face.tobytes(),
                        "embedding": base64.encodebytes(face['embedding'].tobytes()).decode("utf8"),
                    })

    print()

    for writer in writers.values():
        writer.close()


def compute_seg_mask(raw_rgb_image):
    response = SEGMENTATION_YOLO(raw_rgb_image, verbose=False)[0]
    return response.semantic_mask.data.cpu().numpy()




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


def create_masks(config: VisionEncoderDatasetCreationConfig):
    if not config.depth_masking:
        return None

    print(f"Generating {config.depth_masking.count} masks using {mp.cpu_count()} processes...")

    with mp.Pool(processes=mp.cpu_count()) as pool:
        func = partial(generate_single_mask, size=config.depth_masking.size)
        masks = list(tqdm(pool.imap(func, range(config.depth_masking.count)), total=config.depth_masking.count, desc="Generating masks"))

    print("Finished generating masks")

    return np.array(masks, dtype=np.uint8)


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


if __name__ == "__main__":
    create_dataset()
