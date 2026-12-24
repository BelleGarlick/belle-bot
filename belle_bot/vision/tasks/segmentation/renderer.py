import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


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
    cm = plt.get_cmap('rainbow')
    def render_depth(d):
        d = d / (np.max(d) + 1e-8)
        return cm(d)[:, :, :3]

    with torch.no_grad():
        image_pairs = []
        for b_item in test_dl:
            rgb = b_item['rgb'].numpy()
            batch_latent = b_item['latents'].numpy()

            batch_segmentation_y = model(b_item['latents'].to(device))
            batch_segmentation_y = torch.argmax(F.softmax(batch_segmentation_y, dim=1), dim=1)
            batch_segmentation_y = batch_segmentation_y.detach().cpu().numpy()

            for i in range(rgb.shape[0]):
                output_segmentation = (render_depth(batch_segmentation_y[i] / 80) * 255).astype(np.uint8)
                output_segmentation = cv2.resize(output_segmentation, rgb[i].shape[:2][::-1])

                # Create the image grid for a single item (Top: Input RGB+Depth, Bottom: Output RGB+Depth)
                pair = np.hstack((rgb[i], output_segmentation))
                image_pairs.append(pair)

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

