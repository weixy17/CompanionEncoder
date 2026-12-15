"""Similarity losses shared by the affine and deformable registration models."""
import math

import tensorflow as tf


def local_ncc_loss(fixed, moving, window_size=16, epsilon=1e-5):
    """Return ``1 - Local NCC`` for 1D, 2D, or 3D channel-last tensors.

    Parameters
    ----------
    fixed, moving : tf.Tensor
        Tensors with shape ``[batch, *spatial_shape, channels]``. They must
        have compatible shapes and a statically known channel count.
    window_size : int or sequence of int, optional
        Size of the local window along each spatial dimension. The default of
        16 matches the Local NCC fine-tuning setting used for ComE.
    epsilon : float, optional
        Numerical-stability constant used for the local variances.

    Notes
    -----
    The correlation is signed: negatively correlated windows increase the
    loss instead of being clipped to zero. ``SAME`` convolution matches the
    zero-padded boundary convention of the original fine-tuning code.
    """
    fixed = tf.convert_to_tensor(fixed)
    moving = tf.cast(tf.convert_to_tensor(moving), fixed.dtype)

    rank = fixed.shape.rank
    if rank is None:
        raise ValueError('Local NCC requires a statically known tensor rank')
    spatial_dims = rank - 2
    if spatial_dims not in (1, 2, 3):
        raise ValueError(
            'Local NCC expects 1D, 2D, or 3D channel-last tensors; '
            'received rank {}'.format(rank))
    if not fixed.shape.is_compatible_with(moving.shape):
        raise ValueError(
            'Local NCC inputs must have compatible shapes: {} vs {}'.format(
                fixed.shape, moving.shape))

    if isinstance(window_size, int):
        window = [window_size] * spatial_dims
    else:
        window = list(window_size)
        if len(window) != spatial_dims:
            raise ValueError(
                'window_size must contain {} values'.format(spatial_dims))
    if any(size <= 0 for size in window):
        raise ValueError('window_size values must be positive')
    if epsilon <= 0:
        raise ValueError('epsilon must be positive')

    channels = fixed.shape.as_list()[-1]
    if channels is None:
        raise ValueError('Local NCC requires a statically known channel count')

    convolution = getattr(tf.nn, 'conv{}d'.format(spatial_dims))
    sum_filter = tf.ones(window + [channels, 1], dtype=fixed.dtype)
    strides = 1 if spatial_dims == 1 else [1] * rank

    def local_sum(values):
        return convolution(values, sum_filter, strides, padding='SAME')

    fixed_sum = local_sum(fixed)
    moving_sum = local_sum(moving)
    fixed_squared_sum = local_sum(tf.square(fixed))
    moving_squared_sum = local_sum(tf.square(moving))
    product_sum = local_sum(fixed * moving)

    sample_count = tf.cast(math.prod(window) * channels, fixed.dtype)
    covariance = product_sum - fixed_sum * moving_sum / sample_count
    fixed_variance = tf.maximum(
        fixed_squared_sum - tf.square(fixed_sum) / sample_count, epsilon)
    moving_variance = tf.maximum(
        moving_squared_sum - tf.square(moving_sum) / sample_count, epsilon)

    correlation = covariance / tf.sqrt(
        fixed_variance * moving_variance + epsilon)
    correlation = tf.clip_by_value(correlation, -1.0, 1.0)
    return 1.0 - tf.reduce_mean(correlation)
