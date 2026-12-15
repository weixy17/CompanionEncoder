"""ComE model, stage 2: deformable registration.

The network structure is the same as in stage 1: two modality-specific encoders map
the fixed and the moving image into the common space and one weight-shared stem is
applied in cascade. Here the stem is a U-Net (VTN) predicting a dense displacement
field, and the cascade is composed by warping the displacement fields. The inputs
include the per-sample affine matrix delta and translation produced by stage 1. The
RTCC regulariser composes those affine flows with the predicted deformable flows and
is evaluated only inside the valid region of the volumes.
"""
import numpy as np
import tensorflow as tf

from base_networks import Encoder, VTN, affine_flow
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
    """ComE network for unsupervised cross-modality deformable registration.

    Parameters
    ----------
    n_cascades : int
        Number of cascades; the same U-Net is applied n_cascades times.
    reg_factor : float
        Weight of the smoothness regulariser of the displacement field.
    """

    RTCC_WEIGHT = 100.0

    def __init__(self, n_cascades, rep=1, reg_factor=1.0):
        super().__init__()
        self.reg_factor = reg_factor
        if n_cascades <= 0:
            raise ValueError('n_cascades must be positive')
        self.encoder1 = Encoder('Encoder1')
        self.encoder2 = Encoder('Encoder2')
        self.regnet = VTN("deform_stem", flow_multiplier=1.0 / n_cascades)

        # only the last cascade contributes the similarity term, all cascades contribute
        # their smoothness term
        self.stems = [
            {'raw_weight': 0.0}
            for _ in range(n_cascades * rep)
        ]
        self.stems[-1]['raw_weight'] = 1

        self.reconstruction = SpatialTransformer(fill_value=0)
        self.reconstructionseg = SpatialTransformer('nearest', fill_value=0)

    def _run_deformable_cascade(self, fixed_encoded, moving_augmented):
        """Run one registration direction and compose every predicted flow."""
        cascade_results = []

        for _ in self.stems:
            moving_input = (moving_augmented if not cascade_results
                            else cascade_results[-1]['warped'])
            result = self.regnet(fixed_encoded, moving_input)

            if cascade_results:
                previous_flow = cascade_results[-1]['agg_flow']
                result['agg_flow'] = (
                    self.reconstruction(previous_flow, result['flow'])
                    + result['flow'])
            else:
                result['agg_flow'] = result['flow']

            aggregate_flow = result['agg_flow']
            result['warped'] = self.reconstruction(
                moving_augmented, aggregate_flow)
            cascade_results.append(result)

        return cascade_results

    def _add_cascade_losses(self, cascade_results, fixed_encoded):
        """Attach similarity, smoothness, and weighted losses to each cascade."""
        for result, params in zip(cascade_results, self.stems):
            result['raw_loss'] = self.similarity_loss(
                fixed_encoded, result['warped'])
            result['reg_loss'] = (
                self.regularize_loss(result['flow']) * self.reg_factor)
            result['loss'] = (
                result['reg_loss'] + result['raw_loss'] * params['raw_weight'])

        total_loss = sum(result['loss'] for result in cascade_results)
        regularization_loss = sum(
            result['reg_loss'] for result in cascade_results)
        similarity_loss = sum(
            result['raw_loss']
            for result, params in zip(cascade_results, self.stems)
            if params['raw_weight'] > 0)
        return total_loss, regularization_loss, similarity_loss

    @staticmethod
    def _compose_affine_with_dense_flow(matrix_delta, affine_displacement,
                                        dense_flow):
        """Return the exact displacement of ``T_affine ∘ T_dense``.

        For ``T_affine(x) = (I + W)x + b`` and
        ``T_dense(x) = x + u(x)``, the composed displacement is
        ``u_affine(x) + (I + W)u(x)``. This expression does not resample a
        displacement field, so it introduces no interpolation or boundary
        fill error. The dense component cannot in general be represented by
        an affine matrix.
        """
        transformed_dense_flow = (
            dense_flow
            + tf.einsum('bij,bxyzj->bxyzi', matrix_delta, dense_flow))
        return affine_displacement + transformed_dense_flow

    @staticmethod
    def _masked_flow_penalty(flow, mask):
        """Return the original RTCC flow penalty before its factor of 100.

        This preserves the loss scale used by the released training code:
        ``sqrt(l2_loss(masked_flow))`` is divided by the number of elements in
        one complete displacement field, not by the number of valid elements.
        """
        mask = tf.cast(mask, flow.dtype)
        masked_flow = flow * mask
        half_squared_error = tf.nn.l2_loss(masked_flow)
        element_count = tf.cast(
            tf.reduce_prod(tf.shape(flow)[1:]), flow.dtype)

        # Preserve the exact zero value while avoiding the undefined gradient
        # of sqrt at zero.
        has_error = half_squared_error > 0
        safe_half_squared_error = tf.where(
            has_error, half_squared_error,
            tf.ones_like(half_squared_error))
        root_l2 = tf.where(
            has_error,
            tf.sqrt(safe_half_squared_error),
            tf.zeros_like(half_squared_error))
        return root_l2 / element_count

    def _rtcc_loss(self, moving_to_fixed_flow, fixed_to_moving_flow,
                   fixed_mask, moving_mask):
        """Return the weighted round-trip penalties in their native domains.

        ``moving_to_fixed_flow`` maps a fixed-grid coordinate to the moving
        image, while ``fixed_to_moving_flow`` maps a moving-grid coordinate to
        the fixed image.  Each round trip therefore requires only one flow
        interpolation; the affine and dense parts have already been composed
        analytically before this method is called.  The masked flow penalties
        retain the normalization and factor of 100 used in the paper's code.
        """
        moving_cycle = (
            self.reconstruction(
                moving_to_fixed_flow, fixed_to_moving_flow)
            + fixed_to_moving_flow)
        fixed_cycle = (
            self.reconstruction(
                fixed_to_moving_flow, moving_to_fixed_flow)
            + moving_to_fixed_flow)

        # A cycle is valid where its sole flow interpolation samples inside
        # the source grid.  Stop gradients through these geometric masks.
        moving_valid = self.reconstructionseg(
            tf.ones_like(fixed_mask), fixed_to_moving_flow)
        fixed_valid = self.reconstructionseg(
            tf.ones_like(moving_mask), moving_to_fixed_flow)
        moving_effective_mask = moving_mask * tf.stop_gradient(moving_valid)
        fixed_effective_mask = fixed_mask * tf.stop_gradient(fixed_valid)

        moving_rtcc_loss = self._masked_flow_penalty(
            moving_cycle, moving_effective_mask)
        fixed_rtcc_loss = self._masked_flow_penalty(
            fixed_cycle, fixed_effective_mask)
        return (
            self.RTCC_WEIGHT * moving_rtcc_loss,
            self.RTCC_WEIGHT * fixed_rtcc_loss,
        )

    def call(self, inputs):
        """inputs = (img1, img2, seg1, seg2,
                     fixed_affine_matrix_delta, moving_affine_matrix_delta,
                     fixed_affine_translation, moving_affine_translation)

        All images are [batch, 128, 128, 128, 1] with intensities in [0, 255].  For the
        deformable stage the affine transforms of the RTCC regulariser are the
        per-pair transforms stored in each dataset sample's W and b fields.
        """
        (img1, img2, seg1, seg2,
         fixed_affine_matrix_delta, moving_affine_matrix_delta,
         fixed_affine_translation, moving_affine_translation) = inputs
        img1 = img1 / 255.0
        img2 = img2 / 255.0

        len1, len2, len3 = img1.shape.as_list()[1:4]
        fixed_affine_flow = affine_flow(
            fixed_affine_matrix_delta, fixed_affine_translation,
            len1, len2, len3)
        moving_affine_flow = affine_flow(
            moving_affine_matrix_delta, moving_affine_translation,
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

        # ---- remove the affine part of the pair ----------------------------
        img1aug = self.reconstruction(img1, fixed_affine_flow)
        img2aug = self.reconstruction(img2, moving_affine_flow)
        img1_whole_maskaug = self.reconstructionseg(
            img1_whole_mask, fixed_affine_flow)
        img2_whole_maskaug = self.reconstructionseg(
            img2_whole_mask, moving_affine_flow)
        img1aug = img1aug * img1_whole_maskaug
        img2aug = img2aug * img2_whole_maskaug

        # ---- cascaded deformable registration, moving -> fixed --------------
        stem_results = self._run_deformable_cascade(img1, img2aug)
        loss1, reg_loss, raw_loss = self._add_cascade_losses(
            stem_results, img1)
        flow = stem_results[-1]['agg_flow']

        # The predicted transform is non-rigid, so it cannot be composed by
        # matrix multiplication alone. This analytic affine/dense expression
        # is exact and avoids resampling either displacement field.
        moving_to_fixed_flow = self._compose_affine_with_dense_flow(
            moving_affine_matrix_delta, moving_affine_flow, flow)
        warped_seg_moving = self.reconstructionseg(seg2, moving_to_fixed_flow)
        warped_seg_movingaffine = self.reconstructionseg(
            seg2, moving_affine_flow)
        dice_score, jacc_score = mask_metrics(seg1, warped_seg_moving)
        dice_score_affine, jacc_score_affine = mask_metrics(seg1, warped_seg_movingaffine)
        dice_score_ori, jacc_score_ori = mask_metrics(seg1, seg2)

        # ---- cascaded deformable registration, fixed -> moving --------------
        stem_results_inv = self._run_deformable_cascade(img2, img1aug)
        loss_inv, _, _ = self._add_cascade_losses(stem_results_inv, img2)
        flow_inv = stem_results_inv[-1]['agg_flow']

        fixed_to_moving_flow = self._compose_affine_with_dense_flow(
            fixed_affine_matrix_delta, fixed_affine_flow, flow_inv)
        warped_seg_fixed = self.reconstructionseg(seg1, fixed_to_moving_flow)
        dice_score_inv, jacc_score_inv = mask_metrics(warped_seg_fixed, seg2)
        dice_score_affine_inv, jacc_score_affine_inv = mask_metrics(
            self.reconstructionseg(seg1, fixed_affine_flow), seg2)

        # Both affine/deformable round trips should reduce to the identity.
        ori_flow_loss, ori_flow_loss2 = self._rtcc_loss(
            moving_to_fixed_flow=moving_to_fixed_flow,
            fixed_to_moving_flow=fixed_to_moving_flow,
            fixed_mask=img1_whole_mask,
            moving_mask=img2_whole_mask,
        )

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

    def regularize_loss(self, flow):
        """Mean squared first-order difference of a dense displacement field."""
        return ((tf.nn.l2_loss(flow[:, 1:, :, :] - flow[:, :-1, :, :]) +
                 tf.nn.l2_loss(flow[:, :, 1:, :] - flow[:, :, :-1, :]) +
                 tf.nn.l2_loss(flow[:, :, :, 1:] - flow[:, :, :, :-1]))
                / np.prod(flow.shape.as_list()[1:5]))
