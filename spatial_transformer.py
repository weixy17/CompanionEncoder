import tensorflow as tf
from tensorflow.keras.layers import Layer
import neurite as ne


class SpatialTransformer(Layer):
    """Apply a dense displacement field to every image in a batch.

    If you find this layer useful, please cite:

      Unsupervised Learning for Fast Probabilistic Diffeomorphic Registration
      Adrian V. Dalca, Guha Balakrishnan, John Guttag, Mert R. Sabuncu
      MICCAI 2018.

    This implementation is adapted from VoxelMorph and uses Neurite's
    interpolation utility.
    """

    def __init__(self, interp_method='linear', fill_value=None, **kwargs):
        self.interp_method = interp_method
        self.fill_value = fill_value
        super().__init__(**kwargs)

    def call(self, image, flow):
        return tf.map_fn(
            self._transform_one,
            [image, flow],
            fn_output_signature=image.dtype)

    def _transform_one(self, inputs):
        image, flow = inputs
        spatial_shape = flow.shape.as_list()[:-1]
        dimension_count = len(image.shape) - 1
        if flow.shape[-1] != dimension_count:
            raise ValueError('flow dimensionality does not match image')

        mesh = ne.utils.volshape_to_meshgrid(spatial_shape, indexing='ij')
        mesh = [tf.cast(axis, flow.dtype) for axis in mesh]
        locations = [
            mesh[axis] + flow[..., axis]
            for axis in range(dimension_count)
        ]
        return ne.utils.interpn(
            image,
            locations,
            interp_method=self.interp_method,
            fill_value=self.fill_value)
