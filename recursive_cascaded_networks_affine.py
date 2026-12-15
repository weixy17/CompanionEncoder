"""ComE model, stage 1: affine registration.

Two modality-specific encoders (Encoder1 / Encoder2) map the fixed and the moving
image into a modality-invariant common space.  A single weight-shared stem
(VTNAffineStem) is applied in cascade; the affine matrices predicted by successive
cascades are composed exactly, so the network always works on the already aligned
image.  Both directions (moving->fixed and fixed->moving) are trained, and the
Random-Transformation Cycle-Consistency (RTCC) regulariser composes the two random
augmentation transforms with the two prediction branches and penalises any
deviation of the composed transform from the identity.
"""
import numpy as np
import tensorflow as tf

from base_networks import Encoder, VTNAffineStem, affine_flow
from similarity_losses import local_ncc_loss as compute_local_ncc_loss
from spatial_transformer import SpatialTransformer


def mask_metrics(seg1, seg2):
    """Dice and Jaccard between two binary segmentations, averaged over the batch."""
    sizes = np.prod(seg1.shape.as_list()[1:])
    seg1 = tf.cast(tf.reshape(seg1, [-1, sizes]) > 0, tf.float32)
    seg2 = tf.cast(tf.reshape(seg2, [-1, sizes]) > 0, tf.float32)

    dice = 2.0 * tf.reduce_sum(seg1 * seg2, axis=-1) / (
        tf.reduce_sum(seg1, axis=-1) + tf.reduce_sum(seg2, axis=-1))
    union = tf.reduce_sum(tf.maximum(seg1, seg2), axis=-1)
    jacc = tf.reduce_sum(tf.minimum(seg1, seg2), axis=-1) / tf.maximum(0.01, union)
    return dice, jacc


class RecursiveCascadedNetworks(tf.keras.Model):
    """ComE network for unsupervised cross-modality affine registration.

    Parameters
    ----------
    n_affinecascades : int
        Number of cascades; the same affine stem is applied n_affinecascades times.
    det_factor, ortho_factor : float
        Weights of the |det(A) - 1| and the orthogonality regularisers of the affine matrix.
    """

    def __init__(self, n_affinecascades, rep=1,
                 det_factor=0.1, ortho_factor=0.1):
        super().__init__()
        self.det_factor = det_factor
        self.ortho_factor = ortho_factor
        if n_affinecascades <= 0:
            raise ValueError('n_affinecascades must be positive')
        self.encoder1 = Encoder('Encoder1')
        self.encoder2 = Encoder('Encoder2')
        self.regnet = VTNAffineStem('affine_stem', trainable=True)

        # only the last cascade contributes the similarity term, all cascades contribute
        # their regularisation term
        self.stems = [
            {'raw_weight': 0.0, 'reg_weight': 0.0}
            for _ in range(n_affinecascades * rep)
        ]
        self.stems[-1]['raw_weight'] = 1

        self.reconstruction = SpatialTransformer(fill_value=0)
        self.reconstructionseg = SpatialTransformer('nearest', fill_value=0)

    @staticmethod
    def _compose_affine(matrix_delta, translation, next_matrix_delta,
                        next_translation):
        """Compose two affine transforms stored as deltas from identity."""
        composed_translation = (
            translation + next_translation
            + tf.einsum('bij,bj->bi', matrix_delta, next_translation))
        composed_matrix_delta = (
            tf.einsum('bij,bjk->bik', matrix_delta, next_matrix_delta)
            + matrix_delta + next_matrix_delta)
        return composed_matrix_delta, composed_translation

    def _run_affine_cascade(self, fixed_encoded, moving_augmented,
                            volume_shape):
        """Run one registration direction and compose all affine predictions."""
        depth, height, width = volume_shape
        cascade_results = []

        for _ in self.stems:
            moving_input = (moving_augmented if not cascade_results
                            else cascade_results[-1]['warped'])
            result = self.regnet(fixed_encoded, moving_input)

            if cascade_results:
                previous = cascade_results[-1]
                aggregate_matrix, aggregate_translation = self._compose_affine(
                    previous['agg_W'], previous['agg_b'],
                    result['W'], result['b'])
                result['agg_W'] = aggregate_matrix
                result['agg_b'] = aggregate_translation
                result['agg_flow'] = affine_flow(
                    aggregate_matrix, aggregate_translation,
                    depth, height, width)
            else:
                result['agg_W'] = result['W']
                result['agg_b'] = result['b']
                result['agg_flow'] = result['flow']

            aggregate_flow = result['agg_flow']
            result['warped'] = self.reconstruction(
                moving_augmented, aggregate_flow)
            cascade_results.append(result)

        return cascade_results

    def _add_cascade_losses(self, cascade_results, fixed_encoded):
        """Attach similarity, affine regularisation, and weighted losses."""
        for result, params in zip(cascade_results, self.stems):
            result['raw_loss'] = self.similarity_loss(
                fixed_encoded, result['warped'])
            result['reg_loss'] = (
                result['det_loss'] * self.det_factor
                + result['ortho_loss'] * self.ortho_factor)
            result['loss'] = (
                result['reg_loss'] * params['reg_weight']
                + result['raw_loss'] * params['raw_weight'])

        total_loss = sum(result['loss'] for result in cascade_results)
        regularization_loss = sum(
            result['reg_loss'] for result in cascade_results)
        similarity_loss = sum(
            result['raw_loss']
            for result, params in zip(cascade_results, self.stems)
            if params['raw_weight'] > 0)
        return total_loss, regularization_loss, similarity_loss

    def _compose_affine_chain(self, matrix_delta, translation, transforms):
        """Compose an ordered sequence of predicted affine transforms."""
        for transform in transforms:
            matrix_delta, translation = self._compose_affine(
                matrix_delta, translation, transform['W'], transform['b'])
        return matrix_delta, translation

    def _rtcc_loss(self, forward_results, reverse_results,
                   fixed_aug_matrix, moving_aug_matrix,
                   fixed_aug_translation, moving_aug_translation,
                   volume_shape):
        """Build both affine RTCC cycles and return residual-flow penalties."""
        depth, height, width = volume_shape

        forward_matrix, forward_translation = self._compose_affine_chain(
            moving_aug_matrix, moving_aug_translation, forward_results)
        forward_matrix, forward_translation = self._compose_affine(
            forward_matrix, forward_translation,
            fixed_aug_matrix, fixed_aug_translation)
        forward_matrix, forward_translation = self._compose_affine_chain(
            forward_matrix, forward_translation, reverse_results)

        reverse_matrix, reverse_translation = self._compose_affine_chain(
            fixed_aug_matrix, fixed_aug_translation, reverse_results)
        reverse_matrix, reverse_translation = self._compose_affine(
            reverse_matrix, reverse_translation,
            moving_aug_matrix, moving_aug_translation)
        reverse_matrix, reverse_translation = self._compose_affine_chain(
            reverse_matrix, reverse_translation, forward_results)

        forward_residual = affine_flow(
            forward_matrix, forward_translation, depth, height, width)
        reverse_residual = affine_flow(
            reverse_matrix, reverse_translation, depth, height, width)
        forward_size = np.prod(forward_residual.shape.as_list()[1:5])
        reverse_size = np.prod(reverse_residual.shape.as_list()[1:5])
        forward_loss = (
            100 * tf.sqrt(tf.nn.l2_loss(forward_residual)) / forward_size)
        reverse_loss = (
            100 * tf.sqrt(tf.nn.l2_loss(reverse_residual)) / reverse_size)
        return forward_loss, reverse_loss

    def call(self, inputs):
        """inputs = (img1, img2, seg1, seg2,
                     augflowW1, augflowW2, augflowb1, augflowb2)

        All images are [batch, 128, 128, 128, 1] with intensities in [0, 255], the
        segmentations are used only for evaluation metrics, and the
        augflowW/b entries are the two random affine transforms of the RTCC
        regulariser.
        """
        (img1, img2, seg1, seg2,
         fixed_aug_matrix_delta, moving_aug_matrix_delta,
         fixed_aug_translation, moving_aug_translation) = inputs
        img1 = img1 / 255.0
        img2 = img2 / 255.0

        len1, len2, len3 = img1.shape.as_list()[1:4]
        augflow1 = affine_flow(
            fixed_aug_matrix_delta, fixed_aug_translation,
            len1, len2, len3)
        augflow2 = affine_flow(
            moving_aug_matrix_delta, moving_aug_translation,
            len1, len2, len3)

        img1_whole_mask = tf.cast(img1 > 0, tf.float32)
        img2_whole_mask = tf.cast(img2 > 0, tf.float32)
        seg1 = tf.cast(seg1 > 128, tf.float32)
        seg2 = tf.cast(seg2 > 128, tf.float32)

        img1 = img1 * img1_whole_mask
        img2 = img2 * img2_whole_mask
        # ---- encode both modalities into the common space -------------------
        enc1 = self.encoder1(img1)
        enc2 = self.encoder2(img2)
        img1 = enc1 * img1_whole_mask
        img2 = enc2 * img2_whole_mask

        # ---- apply the random affine transforms of the RTCC regulariser -----
        img1aug = self.reconstruction(img1, augflow1)
        img2aug = self.reconstruction(img2, augflow2)
        img1_whole_maskaug = self.reconstructionseg(img1_whole_mask, augflow1)
        img2_whole_maskaug = self.reconstructionseg(img2_whole_mask, augflow2)
        img1aug = img1aug * img1_whole_maskaug
        img2aug = img2aug * img2_whole_maskaug
        # ---- cascaded affine registration, moving -> fixed ------------------
        volume_shape = (len1, len2, len3)
        stem_results = self._run_affine_cascade(img1, img2aug, volume_shape)
        loss1, reg_loss, raw_loss = self._add_cascade_losses(stem_results, img1)

        # Compose the moving augmentation and predicted registration exactly
        # in affine-parameter space. Warping one affine displacement field by
        # another would be algebraically equivalent only away from the image
        # boundary, where interpolation/fill values introduce errors.
        moving_to_fixed_matrix, moving_to_fixed_translation = self._compose_affine(
            moving_aug_matrix_delta, moving_aug_translation,
            stem_results[-1]['agg_W'], stem_results[-1]['agg_b'])
        moving_to_fixed_flow = affine_flow(
            moving_to_fixed_matrix, moving_to_fixed_translation,
            len1, len2, len3)
        warped_seg_moving = self.reconstructionseg(seg2, moving_to_fixed_flow)
        dice_score, jacc_score = mask_metrics(seg1, warped_seg_moving)
        # Keep the published metric names for compatibility. Both now refer to
        # the same exact composed affine transform instead of two numerically
        # different dense-flow compositions.
        dice_score_affine = dice_score
        jacc_score_affine = jacc_score
        dice_score_ori, jacc_score_ori = mask_metrics(seg1, seg2)

        # ---- cascaded affine registration, fixed -> moving ------------------
        stem_results_inv = self._run_affine_cascade(img2, img1aug, volume_shape)
        loss_inv, _, _ = self._add_cascade_losses(stem_results_inv, img2)

        fixed_to_moving_matrix, fixed_to_moving_translation = self._compose_affine(
            fixed_aug_matrix_delta, fixed_aug_translation,
            stem_results_inv[-1]['agg_W'], stem_results_inv[-1]['agg_b'])
        fixed_to_moving_flow = affine_flow(
            fixed_to_moving_matrix, fixed_to_moving_translation,
            len1, len2, len3)
        warped_seg_fixed = self.reconstructionseg(seg1, fixed_to_moving_flow)
        dice_score_inv, jacc_score_inv = mask_metrics(warped_seg_fixed, seg2)
        dice_score_affine_inv, jacc_score_affine_inv = mask_metrics(
            self.reconstructionseg(seg1, augflow1), seg2)

        # ---- RTCC: W2->fixed->moving->W1 and W1->moving->fixed->W2 must be identity
        ori_flow_loss, ori_flow_loss2 = self._rtcc_loss(
            stem_results, stem_results_inv,
            fixed_aug_matrix_delta, moving_aug_matrix_delta,
            fixed_aug_translation, moving_aug_translation, volume_shape)

        loss = (loss1 + loss_inv + ori_flow_loss + ori_flow_loss2) / 2

        ret = {
            'loss': tf.reshape(loss, (1,)),
            'loss1': loss1,
            'loss2': loss_inv,
            'reg_loss1': reg_loss,
            'raw_loss1': raw_loss,
            'ori_flow_loss': ori_flow_loss,
            'ori_flow_loss2': ori_flow_loss2,
            'dice_score1': dice_score,
            'jacc_score1': jacc_score,
            'dice_score_affine1': dice_score_affine,
            'jacc_score_affine1': jacc_score_affine,
            'dice_score_ori1': dice_score_ori,
            'jacc_score_ori1': jacc_score_ori,
            'dice_score_inv1': dice_score_inv,
            'jacc_score_inv1': jacc_score_inv,
            'dice_score_affine_inv1': dice_score_affine_inv,
            'jacc_score_affine_inv1': jacc_score_affine_inv,
        }
        return ret

    def similarity_loss(self, img1, warped_img2):
        """1 - Pearson correlation between the fixed image and the warped moving image."""
        sizes = np.prod(img1.shape.as_list()[1:])
        flatten1 = tf.reshape(img1, [-1, sizes])
        flatten2 = tf.reshape(warped_img2, [-1, sizes])

        mean1 = tf.reshape(tf.reduce_mean(flatten1, axis=-1), [-1, 1])
        mean2 = tf.reshape(tf.reduce_mean(flatten2, axis=-1), [-1, 1])
        var1 = tf.reduce_mean(tf.square(flatten1 - mean1), axis=-1)
        var2 = tf.reduce_mean(tf.square(flatten2 - mean2), axis=-1)
        cov12 = tf.reduce_mean((flatten1 - mean1) * (flatten2 - mean2), axis=-1)
        pearson_r = cov12 / tf.sqrt((var1 + 1e-4) * (var2 + 1e-4))

        return tf.reduce_mean(1 - pearson_r)

    def local_ncc_loss(self, img1, warped_img2, window_size=16, epsilon=1e-5):
        """Local NCC loss available for optional second-stage fine-tuning."""
        return compute_local_ncc_loss(
            img1, warped_img2, window_size=window_size, epsilon=epsilon)
