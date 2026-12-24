import webdataset as wds
from torch.utils.data import DataLoader

from belle_bot.vision.config import VisionEncoderTrainingConfig
from belle_bot.vision.tasks.utils.data import get_infinite_dataloader
from belle_bot.vision.tasks.utils.models import TaskDefinition


def load_dataset(
        config: VisionEncoderTrainingConfig,
        task_def: TaskDefinition,
        device
):
    train_dataset = (
        wds.WebDataset(config.training_path, resampled=True)
        .shuffle(10000)
        .map(task_def.extract_training_data)
        .batched(config.mini_batch_size, collation_fn=task_def.to_tensor)
    )

    test_dataset = (
        wds.WebDataset(config.testing_path, resampled=True)
        .map(task_def.extract_testing_data)
        .batched(config.mini_batch_size, collation_fn=task_def.to_tensor)
    )

    # Convert to pytorch dataloader
    pin_memory = device.type != 'mps'
    train_dataset = get_infinite_dataloader(
        DataLoader(train_dataset, batch_size=None, pin_memory=pin_memory))
    test_dataset = get_infinite_dataloader(
        DataLoader(test_dataset, batch_size=None, pin_memory=pin_memory))

    return train_dataset, test_dataset
