"""Group / instance normalisation used by the ComE encoders.

The normalisation is applied per group of channels over the whole volume and is
followed by an affine re-scaling with trainable gain and bias.
"""
import math

import tensorflow as tf
from tensorflow.keras.layers import Layer


class GroupContextNorm(Layer):  # 3D, [B, D, H, W, C]
    def __init__(self, gnname, channels_per_group=1, eps=1e-5):
        super().__init__()
        self.channels_per_group = channels_per_group
        self.eps = eps
        self.gnname = gnname

    def build(self, input_shape):
        if len(input_shape) != 5:
            raise ValueError('GroupContextNorm expects [B, D, H, W, C] input')

        self.spatial_shape = tuple(int(size) for size in input_shape[1:4])
        self.channel_count = int(input_shape[-1])
        self.weight = tf.Variable(tf.ones([1, 1, 1, 1, self.channel_count]),
                                  trainable=True, name=self.gnname + 'W')
        self.bias = tf.Variable(tf.zeros([1, 1, 1, 1, self.channel_count]),
                                trainable=True, name=self.gnname + 'b')
        self.built = True

    def call(self, inputs):
        inputs = tf.transpose(inputs, [0, 4, 1, 2, 3])
        group_count = math.floor(self.channel_count / self.channels_per_group)
        if self.channel_count % self.channels_per_group:
            raise ValueError('channels must be divisible by channels_per_group')

        values_per_group = (
            self.channel_count // group_count * math.prod(self.spatial_shape))
        inputs = tf.reshape(inputs, [-1, group_count, values_per_group])
        means, var = tf.nn.moments(inputs, [2], keepdims=True)
        inputs = tf.reshape((inputs - means) / tf.sqrt(var + self.eps),
                            [-1, self.channel_count] + list(self.spatial_shape))
        inputs = tf.transpose(inputs, [0, 2, 3, 4, 1])

        return inputs * self.weight + self.bias
