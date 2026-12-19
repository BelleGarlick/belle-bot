import base64
import json
from typing import Literal

import random

import webdataset as wds
from tqdm import tqdm

from belle_bot.utils.cli import clpy
from belle_bot.vision.config import VisionEncoderDatasetCreationConfig
from houston.client.py import replays

# TODO
#  choose a different aspect ratio rather than making everything square
#  upload the dataset to houston once done
#  remove the downsampling from in here and just do the downsampler

config = clpy.parse_cli_args(VisionEncoderDatasetCreationConfig())
clpy.print_values(config)


def get_replay_ids(subset: Literal["train", "test"] | None):
    filter = ["dataset/vision/encoder"]
    if subset:
        filter += [subset]

    replay_ids = replays.query_replays(
        config.houston,
        page=0,
        tags=filter
    )['replays']

    return sorted([x["replay_id"] for x in replay_ids])


def create_dataset(shuffle=True):
    replay_ids = get_replay_ids(config.subset)

    # todo at somepoint this may cause memory to grow too large.
    #  at which point we will need to create numerous dataset files
    #  and then in a second step shuffle items from them around and keep mixing them all up
    
    all_items = []

    frequency_map = {}
    if config.frequency_map:
        with open(config.frequency_map) as f:
            frequency_map = json.load(f)

    skipped_frames = 0
    for replay_idx, replay_id in enumerate(replay_ids):
        replay_file = replays.get_replay_file(config.houston, replay_id)
        lines = replay_file.split("\n")

        frame_idx = 0
        for lidx, line in enumerate(lines):
            print(f"\r{config.subset} Reading {replay_idx+1} ({lidx})/{len(replay_ids)} {replay_id}", end="")

            split_tokens = line.split(",")
            if len(split_tokens) < 3:
                continue

            stream = split_tokens[0]
            timestamp = float(split_tokens[1])
            data = json.loads(",".join(split_tokens[2:]))

            if stream == "sensors/camera":
                key = f"{replay_id}/{frame_idx}"

                likelihood = 1 / frequency_map.get(key, 1)

                # If selected, then add the item to the dataset
                if random.random() <= likelihood:
                    all_items.append({
                        "key": key,
                        "replay_id": replay_id,
                        "timestamp": timestamp,
                        "rgb": data['rgb'],
                        "depth": data['depth'],
                    })
                else:
                    skipped_frames += 1

                frame_idx += 1

    print(f"\n{config.subset} Total items collected: {len(all_items)} (skipped {skipped_frames}). {'Shuffling...' if shuffle else ''}")
    if shuffle:
        random.shuffle(all_items)

    with (
        wds.ShardWriter(str(config.path), maxcount=config.max_partition_size) as writer
    ):
        for item_count, item in enumerate(tqdm(all_items, desc=f"{config.subset} Writing")):
            try:
                rgb_bytes = base64.b64decode(item['rgb'])
                depth_bytes = base64.b64decode(item['depth'])
            except Exception:
                rgb_bytes = item['rgb']
                depth_bytes = item['depth']

            data_to_write = {
                "__key__": f"{item_count}",
                "rgb": rgb_bytes,
                "depth": depth_bytes,
                "frame_id": item['key'],
                "json": {
                    "replay_id": item['replay_id'],
                    "timestamp": item['timestamp'],
                },
            }

            writer.write(data_to_write)
    print()


if __name__ == "__main__":
    create_dataset()
