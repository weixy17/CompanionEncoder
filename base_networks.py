"""Building blocks used by the ComE framework.

Encoder         -- modality-specific encoder mapping an image into the common space.
VTN             -- U-Net predicting a dense displacement field (deformable registration).
VTNAffineStem   -- stem predicting a 3x3 affine matrix W and a translation b (affine registration).
"""
import tensorflow as tf
from tensorflow.keras.models import Sequential

from local_context_norm import GroupContextNorm


def LeakyReLU(alpha=0.1, name=None):
    return tf.keras.layers.LeakyReLU(alpha=alpha, name=name)


def convolve(opName, outputChannel, kernelSize, stride, if_bias=True,
             kernel_initializer=tf.keras.initializers.VarianceScaling(
                 scale=1.0, mode='fan_in', distribution='uniform')):
    return tf.keras.layers.Conv3D(outputChannel, kernelSize, strides=stride, padding='same',
                                  activation='linear', use_bias=if_bias, name=opName,
                                  kernel_initializer=kernel_initializer)


def upconvolve(opName, outputChannel, kernelSize, stride):
    return tf.keras.layers.Conv3DTranspose(outputChannel, kernelSize, strides=stride,
                                           padding='same', activation='linear',
                                           use_bias=True, name=opName)


def convolveLeakyReLU(opName, outputChannel, kernelSize, stride, alpha=0.1):
    return Sequential([convolve(opName, outputChannel, kernelSize, stride),
                       LeakyReLU(alpha=alpha, name=opName + '_leakilyrectified')])


def upconvolveLeakyReLU(opName, outputChannel, kernelSize, stride, alpha=0.1):
    return Sequential([upconvolve(opName, outputChannel, kernelSize, stride),
                       LeakyReLU(alpha=alpha, name=opName + '_rectified')])


class Encoder(tf.keras.Model):
    """Maps an image of the native modality into the modality-invariant common space.

    Three locally-connected convolutional blocks with residual (skip) concatenations,
    followed by an instance/group normalisation layer. No down-sampling is used, so the
    output lives on the same voxel grid as the input.

    The unused input-normalisation layer object is kept only to preserve the TensorFlow
    scope numbering used by the released checkpoints; it is never built or executed.
    """

    def __init__(self, name, channels_per_group=1, **kwargs):
        super().__init__(name, **kwargs)
        self.encodername = name
        self._checkpoint_scope_placeholder = GroupContextNorm(
            self.encodername + 'gn', channels_per_group=channels_per_group)
        self.local_context_norm3 = GroupContextNorm(
            self.encodername + 'gn3', channels_per_group=channels_per_group)

        self.encoder_layer1 = convolveLeakyReLU('test1' + self.encodername, 2, 3, 1)
        self.encoder_layer2 = convolveLeakyReLU('test2' + self.encodername, 4, 3, 1)
        self.encoder_layer3 = convolveLeakyReLU('test' + self.encodername, 1, 1, 1)

    def call(self, image):
        x1 = self.encoder_layer1(image)
        x1_cat = tf.concat([x1, image], 4, 'concatfeatures')
        x2 = self.encoder_layer2(x1_cat)
        x2_cat = tf.concat([x2, x1_cat], 4, 'concatfeatures')
        x3 = self.encoder_layer3(x2_cat)
        return self.local_context_norm3(x3)


class VTN(tf.keras.Model):
    """Voxel-transformer style U-Net operating on two concatenated volumes."""

    def __init__(self, name, flow_multiplier=1., channels=16, **kwargs):
        super().__init__(name, **kwargs)
        self.flow_multiplier = flow_multiplier
        self.channels = channels
        self.encodername = name

        self.vtnlayerconv1 = convolveLeakyReLU(self.encodername + 'conv1', self.channels, 3, 2)
        self.vtnlayerconv2 = convolveLeakyReLU(self.encodername + 'conv2', self.channels * 2, 3, 2)
        self.vtnlayerconv3 = convolveLeakyReLU(self.encodername + 'conv3', self.channels * 4, 3, 2)
        self.vtnlayerconv3_1 = convolveLeakyReLU(self.encodername + 'conv3_1', self.channels * 4, 3, 1)
        self.vtnlayerconv4 = convolveLeakyReLU(self.encodername + 'conv4', self.channels * 8, 3, 2)
        self.vtnlayerconv4_1 = convolveLeakyReLU(self.encodername + 'conv4_1', self.channels * 8, 3, 1)
        self.vtnlayerconv5 = convolveLeakyReLU(self.encodername + 'conv5', self.channels * 16, 3, 2)
        self.vtnlayerconv5_1 = convolveLeakyReLU(self.encodername + 'conv5_1', self.channels * 16, 3, 1)
        self.vtnlayerconv6 = convolveLeakyReLU(self.encodername + 'conv6', self.channels * 32, 3, 2)
        self.vtnlayerconv6_1 = convolveLeakyReLU(self.encodername + 'conv6_1', self.channels * 32, 3, 1)

        self.vtnlayerpred6 = convolve(self.encodername + 'pred6', 3, 3, 1)
        self.vtnlayerupsamp6to5 = upconvolve(self.encodername + 'upsamp6to5', 3, 4, 2)
        self.vtnlayerdeconv5 = upconvolveLeakyReLU(self.encodername + 'deconv5', self.channels * 16, 4, 2)

        self.vtnlayerpred5 = convolve(self.encodername + 'pred5', 3, 3, 1)
        self.vtnlayerupsamp5to4 = upconvolve(self.encodername + 'upsamp5to4', 3, 4, 2)
        self.vtnlayerdeconv4 = upconvolveLeakyReLU(self.encodername + 'deconv4', self.channels * 8, 4, 2)

        self.vtnlayerpred4 = convolve(self.encodername + 'pred4', 3, 3, 1)
        self.vtnlayerupsamp4to3 = upconvolve(self.encodername + 'upsamp4to3', 3, 4, 2)
        self.vtnlayerdeconv3 = upconvolveLeakyReLU(self.encodername + 'deconv3', self.channels * 4, 4, 2)

        self.vtnlayerpred3 = convolve(self.encodername + 'pred3', 3, 3, 1)
        self.vtnlayerupsamp3to2 = upconvolve(self.encodername + 'upsamp3to2', 3, 4, 2)
        self.vtnlayerdeconv2 = upconvolveLeakyReLU(self.encodername + 'deconv2', self.channels * 2, 4, 2)

        self.vtnlayerpred2 = convolve(self.encodername + 'pred2', 3, 3, 1)
        self.vtnlayerupsamp2to1 = upconvolve(self.encodername + 'upsamp2to1', 3, 4, 2)
        self.vtnlayerdeconv1 = upconvolveLeakyReLU(self.encodername + 'deconv1', self.channels, 4, 2)

        self.vtnlayerpred0 = upconvolve(self.encodername + 'upsamp1to0', 3, 4, 2)

    def call(self, fixed_image, moving_image):
        concatImgs = tf.concat([fixed_image, moving_image], 4, 'concatImgs')

        conv1 = self.vtnlayerconv1(concatImgs)
        conv2 = self.vtnlayerconv2(conv1)
        conv3 = self.vtnlayerconv3(conv2)
        conv3_1 = self.vtnlayerconv3_1(conv3)
        conv4 = self.vtnlayerconv4(conv3_1)
        conv4_1 = self.vtnlayerconv4_1(conv4)
        conv5 = self.vtnlayerconv5(conv4_1)
        conv5_1 = self.vtnlayerconv5_1(conv5)
        conv6 = self.vtnlayerconv6(conv5_1)
        conv6_1 = self.vtnlayerconv6_1(conv6)

        pred6 = self.vtnlayerpred6(conv6_1)
        upsamp6to5 = self.vtnlayerupsamp6to5(pred6)
        deconv5 = self.vtnlayerdeconv5(conv6_1)
        concat5 = tf.concat([conv5_1, deconv5, upsamp6to5], 4, 'concat5')

        pred5 = self.vtnlayerpred5(concat5)
        upsamp5to4 = self.vtnlayerupsamp5to4(pred5)
        deconv4 = self.vtnlayerdeconv4(concat5)
        concat4 = tf.concat([conv4_1, deconv4, upsamp5to4], 4, 'concat4')

        pred4 = self.vtnlayerpred4(concat4)
        upsamp4to3 = self.vtnlayerupsamp4to3(pred4)
        deconv3 = self.vtnlayerdeconv3(concat4)
        concat3 = tf.concat([conv3_1, deconv3, upsamp4to3], 4, 'concat3')

        pred3 = self.vtnlayerpred3(concat3)
        upsamp3to2 = self.vtnlayerupsamp3to2(pred3)
        deconv2 = self.vtnlayerdeconv2(concat3)
        concat2 = tf.concat([conv2, deconv2, upsamp3to2], 4, 'concat2')

        pred2 = self.vtnlayerpred2(concat2)
        upsamp2to1 = self.vtnlayerupsamp2to1(pred2)
        deconv1 = self.vtnlayerdeconv1(concat2)
        concat1 = tf.concat([conv1, deconv1, upsamp2to1], 4, 'concat1')

        pred0 = self.vtnlayerpred0(concat1)
        return {'flow': pred0 * self.flow_multiplier}


def affine_flow(matrix_delta, translation, depth, height, width):
    """Convert affine parameters into a dense displacement field.

    The transform is represented as a matrix delta from identity and a translation:
    `x -> (identity + matrix_delta) x + translation`.
    """
    translation = tf.reshape(translation, [-1, 1, 1, 1, 3])
    depth_coordinates = tf.range(
        -(depth - 1) / 2.0, depth / 2.0, 1.0, tf.float32)
    depth_coordinates = tf.reshape(
        depth_coordinates, [1, -1, 1, 1, 1])
    height_coordinates = tf.range(
        -(height - 1) / 2.0, height / 2.0, 1.0, tf.float32)
    height_coordinates = tf.reshape(
        height_coordinates, [1, 1, -1, 1, 1])
    width_coordinates = tf.range(
        -(width - 1) / 2.0, width / 2.0, 1.0, tf.float32)
    width_coordinates = tf.reshape(
        width_coordinates, [1, 1, 1, -1, 1])
    depth_delta = tf.reshape(
        matrix_delta[:, :, 0], [-1, 1, 1, 1, 3])
    height_delta = tf.reshape(
        matrix_delta[:, :, 1], [-1, 1, 1, 1, 3])
    width_delta = tf.reshape(
        matrix_delta[:, :, 2], [-1, 1, 1, 1, 3])
    return (
        depth_coordinates * depth_delta
        + height_coordinates * height_delta
        + width_coordinates * width_delta
        + translation)


def det3x3(matrix):
    matrix = [[matrix[:, i, j] for j in range(3)] for i in range(3)]
    return tf.add_n([
        matrix[0][0] * matrix[1][1] * matrix[2][2],
        matrix[0][1] * matrix[1][2] * matrix[2][0],
        matrix[0][2] * matrix[1][0] * matrix[2][1]
    ]) - tf.add_n([
        matrix[0][0] * matrix[1][2] * matrix[2][1],
        matrix[0][1] * matrix[1][0] * matrix[2][2],
        matrix[0][2] * matrix[1][1] * matrix[2][0]
    ])


class VTNAffineStem(tf.keras.Model):
    """Predicts an affine transform from a pair of (encoded) images."""

    def __init__(self, name, flow_multiplier=1., **kwargs):
        super().__init__(name, **kwargs)
        self.flow_multiplier = flow_multiplier
        self.conv_layers = [
            convolveLeakyReLU('conv1affine', 16, 3, 2),
            convolveLeakyReLU('conv2affine', 32, 3, 2),
            convolveLeakyReLU('conv3affine', 64, 3, 2),
            convolveLeakyReLU('conv3_1affine', 64, 3, 1),
            convolveLeakyReLU('conv4affine', 128, 3, 2),
            convolveLeakyReLU('conv4_1affine', 128, 3, 1),
            convolveLeakyReLU('conv5affine', 256, 3, 2),
            convolveLeakyReLU('conv5_1affine', 256, 3, 1),
            convolveLeakyReLU('conv6affine', 512, 3, 2),
            convolveLeakyReLU('conv6_1affine', 512, 3, 1)
        ]
        self.conv7_W = tf.keras.layers.Conv3D(9, [2, 2, 2], strides=1, padding='valid',
                                              activation='linear', use_bias=False,
                                              name='conv7_Waffine')
        self.conv7_b = tf.keras.layers.Conv3D(3, [2, 2, 2], strides=1, padding='valid',
                                              activation='linear', use_bias=False,
                                              name='conv7_baffine')

    def call(self, fixed_image, moving_image):
        x = tf.concat([fixed_image, moving_image], 4, 'coloncatImgs')
        for layer in self.conv_layers:
            x = layer(x)

        matrix_delta = tf.reshape(
            self.conv7_W(x), [-1, 3, 3]) * self.flow_multiplier
        translation = tf.reshape(
            self.conv7_b(x), [-1, 3]) * self.flow_multiplier
        identity_matrix = tf.eye(3, batch_shape=[1])
        affine_matrix = matrix_delta + identity_matrix

        sx, sy, sz = fixed_image.shape.as_list()[1:4]
        flow = affine_flow(matrix_delta, translation, sx, sy, sz)

        # The determinant should stay close to 1 to avoid reflection or scale blow-up.
        det = det3x3(affine_matrix)
        det_loss = tf.nn.l2_loss(det - 1.0)

        # Orthogonality constraint on A^T A.
        eps = 1e-5
        gram_matrix = tf.matmul(affine_matrix, affine_matrix, True)

        def elem_sym_polys_of_eigen_values(M):
            M = [[M[:, i, j] for j in range(3)] for i in range(3)]
            sigma1 = tf.add_n([M[0][0], M[1][1], M[2][2]])
            sigma2 = tf.add_n([
                M[0][0] * M[1][1],
                M[1][1] * M[2][2],
                M[2][2] * M[0][0]
            ]) - tf.add_n([
                M[0][1] * M[1][0],
                M[1][2] * M[2][1],
                M[2][0] * M[0][2]
            ])
            sigma3 = tf.add_n([
                M[0][0] * M[1][1] * M[2][2],
                M[0][1] * M[1][2] * M[2][0],
                M[0][2] * M[1][0] * M[2][1]
            ]) - tf.add_n([
                M[0][0] * M[1][2] * M[2][1],
                M[0][1] * M[1][0] * M[2][2],
                M[0][2] * M[1][1] * M[2][0]
            ])
            return sigma1, sigma2, sigma3

        s1, s2, s3 = elem_sym_polys_of_eigen_values(gram_matrix)
        ortho_loss = s1 + (1 + eps) * (1 + eps) * s2 / s3 - 3 * 2 * (1 + eps)
        ortho_loss = tf.reduce_sum(ortho_loss)

        return {
            'flow': flow,
            # Keep the historical output keys for checkpoint and caller compatibility.
            'W': matrix_delta,
            'b': translation,
            'det_loss': det_loss,
            'ortho_loss': ortho_loss,
        }
