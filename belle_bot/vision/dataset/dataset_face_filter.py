import json

import webdataset as wds
from tqdm import tqdm

from belle_bot.utils.cli import clpy

from belle_bot.vision.config import VisionEncoderDatasetFaceFilterConfig


config = clpy.parse_cli_args(VisionEncoderDatasetFaceFilterConfig())
clpy.print_values(config)


def filter_dataset(config: VisionEncoderDatasetFaceFilterConfig):
    dataset = wds.WebDataset(config.input_path)

    with (
        wds.ShardWriter(config.output_path, maxcount=config.max_partition_size) as writer
    ):
        for i, item in enumerate(tqdm(dataset)):
            faces = json.loads(item['faces'].decode("utf"))
            if not faces:
                continue

            writer.write(item)


if __name__ == "__main__":
    filter_dataset(config)
    print("Done!")
