from typing import Literal

from pydantic import BaseModel, Field

from belle_bot.mapping.positioning.config.positioning_config import MlFlowConfig
from houston.client.py.config import HoustonConfig


class VisionEncoderDatasetCreationMaskConfig(BaseModel):

    count: int = Field(100, description="The number of masks to create which images sample from. 0 disables mask generation.")

    size: int = Field(512, description="The size of each mask.")


class VisionEncoderDatasetCreationConfig(BaseModel):

    houston: HoustonConfig = HoustonConfig()

    max_partition_size: int = Field(100_000, description="The max number of items per dataset item.")

    path: str = Field("train-3-%06d.tar", description="The output file path where the dataset will be created")

    frequency_map: str | None = Field(None, description="If given, items will be downsampled based on the frequency of their cosine similar neighbours. Doing so allows us to downsample similar frames.")

    subset: Literal["train", "test"] = Field("train", description="Which split of data to create..")


class VisionEncoderDatasetImputerConfig(BaseModel):

    mask: VisionEncoderDatasetCreationMaskConfig = VisionEncoderDatasetCreationMaskConfig()

    max_partition_size: int = Field(100_000, description="The max number of items per dataset item.")

    input_path: str = Field("train-{000000..000001}.tar", description="The input file path where the dataset to be imputed comes from")

    output_path: str = Field("train-%06d.tar", description="The output file path where the imputed dataset will be created")


class VisionEncoderDatasetFaceFilterConfig(BaseModel):

    input_path: str = Field("train-{000000..000001}.tar", description="The input file path where the dataset to be filtered comes from")

    output_path: str = Field("train-%06d.tar", description="The output file path with a dataset containing only faces")

    max_partition_size: int = Field(100_000, description="The max number of items per dataset item.")


class VisionEncoderTrainingConfig(BaseModel):

    mlflow: MlFlowConfig = MlFlowConfig()

    houston: HoustonConfig = HoustonConfig()

    training_path: str = Field("", description="Path to training data")

    testing_path: str = Field("", description="Path to testing data")

    task: str = Field("", description="The name of the task to train. depth, segmentation, object_detection and face_detection.")

    # Save the model weights every 50_000 steps
    render_image_every_n_steps: int = Field(50_000, description="Render images every 50_000 steps")

    # Eval the model weights every 50_000 steps
    eval_every_n_steps: int = Field(50_000, description="Eval the model every 10_000 steps")

    # max number of training steps
    max_steps: int = Field(1_000_000, description="max number of training steps")

    # Max number of validation steps to perform while accumulating a validation average
    max_val_steps: int = Field(1000, description="max number of validation steps")

    # The total mini batch size before a gradient update
    mini_batch_size: int = Field(64, description="The gradient accumulation step size")

    # The optimizer learning rate
    learning_rate: float = Field(1e-3, description="The optimiser learning rate")

    encoder_learning_rate_factor: float = Field(0.1, description="Factor to scale the encoder learning rate")

    # The rate to which the learning rate decays. lr = lr * (1- (step/max_steps)^gamma)
    learning_rate_gamma: float = Field(0.4, description="The rate to which the learning rate decays. lr = lr * (1- (step/max_steps)^gamma)")

    checkpoint_name: str = Field("vision_encoder", description="Checkpoint name")

    grad_accumulation_steps: int = Field(1, description="The gradient accumulation steps")
