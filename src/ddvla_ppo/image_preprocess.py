"""Image preprocessing matching DDVLA / OpenVLA-OFT LIBERO evaluation.

DDVLA's evaluation (``experiments/robot/openvla_utils.py``: ``resize_image_for_policy`` then
``center_crop_image``) reproduces its training data pipeline before the HF processor sees the image:

1. JPEG encode and decode, as the RLDS dataset builder stored the demonstrations;
2. resize to 224 with TF lanczos3 + antialias;
3. crop the central 90% of the area and resize back to 224 (training used random 90% crops).

RLinf's OpenVLA-OFT processor skips all three. Use this transform (``image_preprocess=ddvla``) when the
policy was fine-tuned with DDVLA's random-crop augmentation; with RLinf's processor (the default), the
SFT run should disable that augmentation (``--image_aug False``) so train and eval images agree. The
same TF ops are used here so that the uint8 images handed to the processor match DDVLA's.
"""

import numpy as np

IMAGE_SIZE = 224
CROP_SCALE = 0.9

_tf = None


def _tensorflow():
    """Import TF once, kept off the GPUs so it does not reserve memory next to the policy."""
    global _tf
    if _tf is None:
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
        _tf = tf
    return _tf


def ddvla_preprocess(images: np.ndarray) -> np.ndarray:
    """``[N, H, W, 3]`` uint8 LIBERO camera images to ``[N, 224, 224, 3]`` uint8 policy inputs."""
    tf = _tensorflow()
    assert images.ndim == 4 and images.shape[-1] == 3 and images.dtype == np.uint8, (
        f"expected [N, H, W, 3] uint8 images, found shape {images.shape} dtype {images.dtype}"
    )
    out = []
    for image in images:
        x = tf.io.decode_image(tf.image.encode_jpeg(image), expand_animations=False, dtype=tf.uint8)
        x = tf.image.resize(x, (IMAGE_SIZE, IMAGE_SIZE), method="lanczos3", antialias=True)
        x = tf.cast(tf.clip_by_value(tf.round(x), 0, 255), tf.uint8)
        out.append(x)
    x = tf.image.convert_image_dtype(tf.stack(out), tf.float32)

    side = float(np.sqrt(CROP_SCALE))
    offset = (1.0 - side) / 2.0
    n = x.shape[0]
    boxes = tf.constant([[offset, offset, offset + side, offset + side]] * n, dtype=tf.float32)
    x = tf.image.crop_and_resize(x, boxes, tf.range(n), (IMAGE_SIZE, IMAGE_SIZE))
    x = tf.image.convert_image_dtype(tf.clip_by_value(x, 0, 1), tf.uint8, saturate=True)
    return x.numpy()
