import numpy as np
import matplotlib.pyplot as plt
import torch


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
    # todo use this properly
    cm = plt.get_cmap('rainbow')
    def render_depth(d):
        d = d / (np.max(d) + 1e-8)
        return cm(d)[:, :, :3]

    with torch.no_grad():
        image_pairs = []
        for b_item in test_dl:
            x_np = b_item['depth_input'].detach().cpu().numpy()
            depth_detection, depth_encoding, _ = model(
                b_item['depth_input'].to(device),
                b_item['latents'].to(device)
            )

            depth_detection = depth_detection.detach().cpu().numpy()
            # depth_encoding = depth_encoding.detach().cpu().numpy()

            for i in range(x_np.shape[0]):
                pair = np.hstack((
                    render_depth(x_np[i, 0, :, :]),
                    render_depth(depth_detection[i, 0, :, :])
                ))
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

