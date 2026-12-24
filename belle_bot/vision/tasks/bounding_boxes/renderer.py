import numpy as np
import matplotlib.pyplot as plt
import torch

from belle_bot.vision.tasks.bounding_boxes.utils import perform_nms, render_boxes


def render_training_progress(
        model: torch.nn.Module,
        test_dl,
        device: torch.device,
        target_count=16,
):
    """
    Renders up to `target_count` samples in a dynamic grid layout.

    `train_samples` and `test_samples` are lists/deques of batch tensors.
    """
    with torch.no_grad():
        image_pairs = []
        for b_item in test_dl:
            x_np = b_item['rgb'].detach().cpu().numpy()

            batch_detection_y = model(b_item['latents'].to(device))
            batch_detection_y = batch_detection_y.detach().cpu().numpy()

            batch_detection_y = batch_detection_y.reshape((x_np.shape[0], 300, 85))

            batch_detection_y = np.concatenate((
                batch_detection_y[:, :, :4] * 448,
                batch_detection_y[:, :, 4:5],
                np.expand_dims(np.argmax(batch_detection_y[:, :, 5:], axis=2), axis=2)
            ), axis=2)

            for i in range(x_np.shape[0]):
                boxes = perform_nms(torch.tensor(batch_detection_y[i:i+1]))[0]
                image = render_boxes(x_np[i], boxes.detach().cpu().numpy())

                image_pairs.append(image)

            if len(image_pairs) >= target_count:
                break

        # Arrange into rows dynamically (up to 4 items per row)
        items_per_row = 4
        rows = []
        for r in range(0, target_count, items_per_row):
            row_items = image_pairs[r:r + items_per_row]
            if row_items:
                rows.append(np.hstack(row_items))

        grid = np.vstack(rows)

        plt.figure(figsize=(32, 8 * len(rows)))
        plt.title(f"Reconstructions - Left: RGB, Right: Depth | Top: Input, Bottom: Output")
        plt.imshow(np.clip(grid, 0, 255))
        plt.savefig(f"visualisation.png")
        #plt.show()
        plt.close()

        return grid

