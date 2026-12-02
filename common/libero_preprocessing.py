"""Turn LIBERO simulator camera images into Octo inputs, the same way the training data was made.

Copied from OpenVLA's LIBERO evaluation code (get_libero_image and resize_image in
https://github.com/openvla/openvla/blob/main/experiments/robot/libero/libero_utils.py),
changed to resize with dlimp's resize_image, the exact function Octo's data loader uses.
"""

import dlimp as dl
import tensorflow as tf

from common.libero_dataset import IMAGE_SIZES


def preprocess_image(image, size):
    """Simulator image (H, W, 3 uint8) -> image matching the training data at `size`."""
    image = image[::-1, ::-1]  # rotate 180 degrees; the training data was rotated the same way
    image = tf.image.encode_jpeg(image)  # training images were stored as JPEGs,
    image = tf.io.decode_image(image, expand_animations=False, dtype=tf.uint8)  # so add the same compression
    image = dl.transforms.resize_image(image, size)  # same resize as Octo's data loader
    return image.numpy()


def get_octo_images(obs):
    """LIBERO observation -> {"primary": main camera, "wrist": wrist camera}, ready for Octo."""
    return {
        "primary": preprocess_image(obs["agentview_image"], IMAGE_SIZES["primary"]),
        "wrist": preprocess_image(obs["robot0_eye_in_hand_image"], IMAGE_SIZES["wrist"]),
    }
