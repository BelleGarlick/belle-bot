import math
import torch

from belle_bot.utils.ml.metrics_logger import MetricLogger
from belle_bot.vision.training import dataloader

import mlflow
import numpy as np

from belle_bot.utils.cli import clpy
import belle_bot.vision.tasks as tasks
from belle_bot.vision.tasks.utils.models import VisualCortexStepArgs
from belle_bot.mapping.positioning.config.positioning_config import MlFlowConfig
from belle_bot.vision.config import VisionEncoderTrainingConfig

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))

# todo clean up the old data loaders
# todo clean up the training perform steps
# todo add in facial recognition, need to somehow create a seperate dataset of sorts or maybe a new small model entirely seperate to this with its own dataset
# todo allternatively, we crop the latents at the point it's preserved at and have it learn the embedding direction
# todo perhaps to fit it in with the existing traing method and loop we crop the latents and select all faces in the image to extract the batch
#  fiting it in with the existing loop shouldn't be tooo hard

# Dataset setup
# train_path = str("/run/media/belle/Houston/datasets/vision-encoder/v1/train-{000000..000036}.tar")
# test_path = str("/run/media/belle/Houston/datasets/vision-encoder/v1/test-{000000..000007}.tar")

config = clpy.parse_cli_args(VisionEncoderTrainingConfig(
    training_path="/Users/belle/Developer/belle-bot/belle_bot/vision/dataset/train-3-000000-imputed.tar",
    testing_path="/Users/belle/Developer/belle-bot/belle_bot/vision/dataset/train-3-000001-imputed.tar",
    # testing_path="/Users/belle/Developer/belle-bot/belle_bot/vision/training/distillation-test-{000000..000001}.tar",
    mlflow=MlFlowConfig(enabled=False),
    eval_every_n_steps=50,
    # eval_every_n_steps=1000,
    # render_image_every_n_steps=1,
    max_val_steps=100,
    max_steps=200_000,
    mini_batch_size=16,
    task="depth",
))


tasks = {
    "depth": tasks.depth.get_task_definition(DEVICE),
    "segmentation": tasks.segmentation.get_task_definition(DEVICE),
    "object_detection": tasks.bounding_boxes.get_task_definition(DEVICE),
    "face_detection": tasks.face_detection.get_task_definition(DEVICE),
}

task = tasks[config.task]

# task.model.load_state_dict(torch.load(f"visual_cortex_v1_{task_name}.pt"))
# todo have a way to specify which datums are included to speed it up
training_set, testing_set = dataloader.load_dataset(config, DEVICE)

optimizer = torch.optim.AdamW(params=task.model.parameters(), weight_decay=0.01)


if __name__ == "__main__":
    best_val_loss = math.inf

    logger = MetricLogger()

    if config.mlflow.enabled:
        mlflow.set_tracking_uri(config.mlflow.endpoint)
    mlflow.set_experiment(f"vision/{config.task}")
    mlflow_run = mlflow.start_run(run_name=config.mlflow.experiment_name)

    def update_learning_rate(percentage_complete):
        scale = (math.cos(math.pi * percentage_complete) + 1) / 2

        for g in optimizer.param_groups:
            g['lr'] = config.learning_rate * scale

        return config.learning_rate * scale

    with mlflow_run:
        if config.mlflow.enabled:
            mlflow.log_params(clpy.to_dict(config))
            # todo log the training command that would allow for this config

        for step in range(config.max_steps):
            task.model.train()

            # scale the learning rate through training
            percentage_complete = step / config.max_steps
            lr = update_learning_rate(percentage_complete)

            batch = next(training_set)

            task_loss = task.perform_step(
                VisualCortexStepArgs(
                    config=config,
                    batch=batch,
                    model=task.model,
                    percentage_complete=percentage_complete,
                    device=DEVICE,
                )
            )

            # Train the model
            task_loss['loss'].backward()
            task_loss['loss'] = task_loss['loss'].item()
            torch.nn.utils.clip_grad_norm_(task.model.parameters(), max_norm=0.5)

            logger.log(task_loss)
            logger.write_training_metrics(step)

            # Train the model with gradient accumulation for smoother loss
            # curves and generalised training
            if (step + 1) % config.grad_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            # Validation
            if (step + 1) % config.eval_every_n_steps == 0:
                task.model.eval()

                with torch.no_grad():
                    for val_step in range(0, config.max_val_steps, config.mini_batch_size):
                        batch = next(testing_set)

                        task_loss = task.perform_step(
                            VisualCortexStepArgs(
                                config=config,
                                batch=batch,
                                model=task.model,
                                percentage_complete=percentage_complete,
                                device=DEVICE,
                            )
                        )

                        # Add all metrics to the step_results
                        val_loss_items = {}
                        for key, value in task_loss.items():
                            if isinstance(value, torch.Tensor): value = value.item()
                            val_loss_items['val_' + key] = value

                        logger.log(val_loss_items)
                        print(f"\rValidating. Items: {val_step * config.mini_batch_size}", end="")

                    logger.write_validation_metrics(step + 1)

                    task.render(
                        model=task.model,
                        test_dl=testing_set,
                        device=DEVICE,
                    )

                # Save model if validation loss improves
                current_step_loss = np.mean(val_loss_items['val_loss'])
                if current_step_loss < best_val_loss:
                    best_val_loss = current_step_loss
                    torch.save(task.model.state_dict(), f"vision_{config.task}_v1.pt")

                # Log the metrics if enabled
                if config.mlflow.enabled:
                    mlflow.log_metrics({
                        **{key: np.mean(value) for key, value in logger.metrics.items()},
                        "lr": optimizer.param_groups[0]["lr"],
                    }, step=step + 1)

                logger.empty()

            # Render images if the step % is reached
            if ((step + 1) % config.render_image_every_n_steps) == 0 and config.mlflow.enabled:
                task.model.eval()
                mlflow.log_image(
                    key='image',
                    image=task.render(
                        model=task.model,
                        test_dl=testing_set,
                        device=DEVICE,
                    ),
                    step=step + 1,
                )
