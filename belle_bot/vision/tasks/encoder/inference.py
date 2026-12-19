from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def load_encoder(model_path: str) -> ort.InferenceSession:
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.enable_mem_pattern = True

    providers = ["CPUExecutionProvider"]
    if torch.cuda.is_available():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif torch.backends.mps.is_available():
        # Verify speed vs CPUExecutionProvider for your specific ONNX ops
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    return ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)



# TODO say where the encoder comes from and document everything
# enc_path = hf_hub_download("ai-inspire/latentmux-taesd-onnx", "taesd/encoder_fp32.onnx")

# TODO lazy loads these...
encoder = ort.InferenceSession(Path(__file__).parent / "encoder_dynamic.onnx")
decoder = ort.InferenceSession(Path(__file__).parent / "decoder_dynamic.onnx")


def encode_batch(batch: np.ndarray) -> np.ndarray:
    """
    Encoder a batch of images into their latents representations

    Images must be in the pytorch format of B, C (3), H, W

    Args:
        batch (np.ndarray): A batch of images

    Returns:
        np.ndarray: A batch of latent representations
    """
    assert len(batch.shape) == 4, "Batch must be of shape (B, 3, H, W)"
    assert batch.shape[1] == 3, "Images must have 3 channels (B, 3, H, W)"
    assert batch.dtype == np.uint8, "Images must be uint8 0-255"

    # Normalise
    batch = np.array(batch / 255, dtype=np.float32)

    return encoder.run(None, {"x": batch})[0]


def decode(latents: np.ndarray):
    # todo change type to int
    return decoder.run(None, {"x": latents})[0] * 255
