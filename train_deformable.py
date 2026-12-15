"""Training / validation script for stage 2 of ComE (deformable registration).

Stage 2 is trained on the volumes aligned by stage 1 (the HDF5 files referenced by
`datasets_multimodality/deformable.json`). Validate a
released checkpoint with

    python train_deformable.py -g 0 -c weights/deformable/model --validate

The stage-2 volumes are already aligned by stage 1, and every pair carries the affine
transform (W, b) that produced that alignment; the model composes its displacement field
with it and uses it as the transform of the RTCC regulariser.
"""
import argparse
import datetime
import os
import random

import numpy as np

import logger
from data_util.brain_dataset import Dataset, Split

SOLVER_ROOT = os.path.dirname(os.path.realpath(__file__))
tf = None


def load_tensorflow():
    """Import TensorFlow lazily so importing this module has no GPU side effects."""
    global tf
    if tf is None:
        import tensorflow as tensorflow
        tf = tensorflow
    return tf


def build_parser():
    """Build the command-line parser without parsing process-global arguments."""
    parser = argparse.ArgumentParser(
        description='ComE stage 2: deformable registration')
    parser.add_argument('-g', '--gpu', default='0', help='GPU device id(s)')
    parser.add_argument(
        '-d', '--dataset',
        default='datasets_multimodality/deformable.json',
        help='data config of the stage-1 aligned data')
    parser.add_argument(
        '-c', '--checkpoint', default=None,
        help="checkpoint to start from, '<run_id>' or '<run_id>:<step>'")
    parser.add_argument(
        '--data_root', default='',
        help='root folder of the HDF5 files of the data config')
    parser.add_argument('--n_cascades', type=int, default=8,
                        help='number of cascaded deformable stems')
    parser.add_argument('--rep', type=int, default=1,
                        help='weight sharing of the cascaded stems')
    parser.add_argument('--batch', type=int, default=1,
                        help='image pairs per step')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr_steps', type=int, default=200000,
                        help='steps per learning-rate stage')
    parser.add_argument('--max_steps', type=int, default=0,
                        help='stop after this many steps (0 = never)')
    parser.add_argument('--pair_strategy', choices=('align', 'full'),
                        default='align')
    parser.add_argument('--frozen_encoder', action='store_true',
                        help='do not update the encoders')
    parser.add_argument('--val_steps', type=int, default=50,
                        help='validate every N steps')
    parser.add_argument('--validate', action='store_true',
                        help='only run the validation split')
    parser.add_argument('--name', default=None, help='suffix of the run folder')
    parser.add_argument('--seed', type=int, default=10)
    return parser


def seed_tensorflow(seed=42):
    load_tensorflow()
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def index_generator(n):
    indices = np.arange(n, dtype=int)
    while True:
        np.random.shuffle(indices)
        yield from indices


def build_placeholders(image_size):
    load_tensorflow()
    shape = [None] + list(image_size) + [1]
    ph = {}
    for name in ('img1', 'img2', 'seg1', 'seg2'):
        ph[name] = tf.compat.v1.placeholder(tf.float32, shape=shape, name=name)
    for name in ('fixed_affine_matrix_delta', 'moving_affine_matrix_delta'):
        ph[name] = tf.compat.v1.placeholder(tf.float32, shape=[None, 3, 3], name=name)
    for name in ('fixed_affine_translation', 'moving_affine_translation'):
        ph[name] = tf.compat.v1.placeholder(tf.float32, shape=[None, 3], name=name)
    return ph


ORDER = [
    'img1', 'img2', 'seg1', 'seg2',
    'fixed_affine_matrix_delta', 'moving_affine_matrix_delta',
    'fixed_affine_translation', 'moving_affine_translation',
]


def make_feed(image_size, batch_size):
    """Zero arrays of every placeholder of `build_placeholders`, keyed by placeholder
    name; pass the result through `to_feed_dict` before handing it to `sess.run`."""
    imgs = [batch_size] + list(image_size) + [1]
    feed = dict([(k, np.zeros(imgs, dtype=np.float32))
                 for k in ('img1', 'img2', 'seg1', 'seg2')])
    feed['fixed_affine_matrix_delta'] = np.zeros(
        (batch_size, 3, 3), dtype=np.float32)
    feed['moving_affine_matrix_delta'] = np.zeros(
        (batch_size, 3, 3), dtype=np.float32)
    feed['fixed_affine_translation'] = np.zeros(
        (batch_size, 3), dtype=np.float32)
    feed['moving_affine_translation'] = np.zeros(
        (batch_size, 3), dtype=np.float32)
    return feed


def to_feed_dict(ph, feed):
    """Map the name-keyed arrays of `make_feed` onto the tf placeholders."""
    return dict([(ph[k], v) for k, v in feed.items()])


def fill_sample(feed, i, fixed_sample, moving_sample):
    """Write one (fixed, moving) pair into the i-th slot of the feed dict."""
    feed['img1'][i, ..., 0] = np.asarray(
        fixed_sample['volume'], dtype=np.float32)
    feed['img2'][i, ..., 0] = np.asarray(
        moving_sample['volume'], dtype=np.float32)
    if 'segmentation' in fixed_sample and 'segmentation' in moving_sample:
        feed['seg1'][i, ..., 0] = np.asarray(
            fixed_sample['segmentation'], dtype=np.float32)
        feed['seg2'][i, ..., 0] = np.asarray(
            moving_sample['segmentation'], dtype=np.float32)
    feed['fixed_affine_matrix_delta'][i, ...] = fixed_sample['W']
    feed['moving_affine_matrix_delta'][i, ...] = moving_sample['W']
    feed['fixed_affine_translation'][i, ...] = fixed_sample['b']
    feed['moving_affine_translation'][i, ...] = moving_sample['b']


TRAIN_KEYS = ['loss', 'loss1', 'loss2', 'reg_loss1', 'raw_loss1',
              'ori_flow_loss', 'ori_flow_loss2']
VAL_KEYS = ['dice_score1', 'jacc_score1', 'dice_score_affine1',
            'jacc_score_affine1', 'dice_score_ori1', 'jacc_score_ori1', 'dice_score_inv1',
            'jacc_score_inv1', 'dice_score_affine_inv1', 'jacc_score_affine_inv1']


def validate(sess, output, ph, feed, pairs):
    """Run the whole validation split once."""
    results = dict([(key, []) for key in VAL_KEYS])
    metric_output = dict([(key, output[key]) for key in VAL_KEYS])
    for d1, d2 in pairs:
        fill_sample(feed, 0, d1, d2)
        predictions = sess.run(metric_output, feed_dict=to_feed_dict(ph, feed))
        for key in VAL_KEYS:
            results[key].append(np.atleast_1d(predictions[key]))
    return dict([(k, np.concatenate(v, axis=0)) for k, v in results.items()])


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    from recursive_cascaded_networks_deformable import RecursiveCascadedNetworks

    load_tensorflow()
    tf.compat.v1.disable_eager_execution()
    tf.config.optimizer.set_jit(True)
    seed_tensorflow(args.seed)

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    print('GPUs: {}'.format(gpus))

    dataset = Dataset(args.dataset, pair_strategy=args.pair_strategy, root=args.data_root)
    image_size = dataset.image_size
    train_pairs = dataset.pairs(Split.TRAIN, args.pair_strategy)
    val_pairs = dataset.pairs(Split.VALID, 'align')
    print('train={}, val={}'.format(len(train_pairs), len(val_pairs)))

    # ---- graph -------------------------------------------------------------
    ph = build_placeholders(image_size)
    model = RecursiveCascadedNetworks(args.n_cascades, rep=args.rep)
    with tf.device('/gpu:0'):
        output = model([ph[k] for k in ORDER])
        if not args.validate:
            learning_rate = tf.compat.v1.placeholder(
                tf.float32, [], 'learningRate')
            train_output = {
                key: output[key] for key in TRAIN_KEYS
            }
            for key in TRAIN_KEYS:
                tf.compat.v1.summary.scalar(
                    key, tf.reduce_mean(output[key]))
            summ = tf.compat.v1.summary.merge_all()
            trainable = model.trainable_variables
            if args.frozen_encoder:
                trainable = [v for v in trainable if 'Encoder' not in v.name]
            optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate)
            grads = optimizer.compute_gradients(
                output['loss'], var_list=trainable)
            train_op = optimizer.apply_gradients(grads)

    # ---- bookkeeping -------------------------------------------------------
    steps = 0
    checkpoint = None
    if args.checkpoint is not None:
        checkpoint = args.checkpoint
        if not os.path.isabs(checkpoint):
            checkpoint = os.path.join(SOLVER_ROOT, checkpoint)
        if ':' in args.checkpoint:
            checkpoint, steps = checkpoint.rsplit(':', 1)
            steps = int(steps)
        elif os.path.isdir(checkpoint) and not os.path.exists(checkpoint + '.index'):
            saved = [int(f.split('.')[0].split('-')[-1]) for f in os.listdir(checkpoint)
                     if f.endswith('.index')]
            steps = max(saved)
            checkpoint = os.path.join(checkpoint, 'model-{}'.format(steps))

    config = tf.compat.v1.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    config.graph_options.optimizer_options.global_jit_level = tf.compat.v1.OptimizerOptions.ON_1

    with tf.compat.v1.Session(config=config) as sess:
        # Checkpoints contain model parameters only. Optimizer moments, learning-phase
        # state and other training bookkeeping are intentionally excluded so released
        # weights remain compact and contain no run-specific state.
        saver = tf.compat.v1.train.Saver(model.variables, max_to_keep=500)
        sess.run(tf.compat.v1.global_variables_initializer())
        if checkpoint is not None:
            saver.restore(sess, checkpoint)
            print('restored {} at step {}'.format(checkpoint, steps))
        sess.graph.finalize()

        val_feed = make_feed(image_size, 1)
        if args.validate:
            results = validate(sess, output, ph, val_feed, val_pairs)
            print('validation; step={}{}'.format(steps, ''.join([
                ', {}= {:.4f}({:.4f})'.format(k, np.mean(v), np.std(v))
                for k, v in results.items()])))
            return

        dt = datetime.datetime.now(
            tz=datetime.timezone(datetime.timedelta(hours=8)))
        run_id = dt.strftime('%b%d-%H%M') + (
            '' if args.name is None else '_' + args.name)
        model_prefix = os.path.join(SOLVER_ROOT, 'weights', run_id)
        learning_rates = [args.lr / 2 ** i for i in range(7)]

        def get_lr(step):
            stage = min(step // args.lr_steps, len(learning_rates) - 1)
            return learning_rates[stage]

        os.makedirs(model_prefix, exist_ok=True)
        logs_root = os.path.join(SOLVER_ROOT, 'logs')
        os.makedirs(logs_root, exist_ok=True)
        log = logger.FileLog(
            os.path.join(logs_root, '{}.log'.format(run_id)), screen=True)
        summary_writer = tf.compat.v1.summary.FileWriter(
            os.path.join(logs_root, run_id), sess.graph)
        log.log('deformable; start={}, train={}, val={}, batch={}'.format(
            steps, len(train_pairs), len(val_pairs), args.batch))

        train_gen = index_generator(len(train_pairs))
        feed = make_feed(image_size, args.batch)
        best_dice = -float('inf')
        try:
            while True:
                lr = get_lr(steps)
                for i in range(args.batch):
                    train_idx = next(train_gen)
                    d1, d2 = train_pairs[train_idx]
                    fill_sample(feed, i, d1, d2)
                feed_dict = to_feed_dict(ph, feed)
                feed_dict[learning_rate] = lr

                fetches = [train_output, train_op]
                if (steps + 1) % 100 == 0:
                    fetches.append(summ)
                fetched = sess.run(fetches, feed_dict=feed_dict)
                predictions = fetched[0]
                steps += 1
                if steps % 100 == 0:
                    summary_writer.add_summary(fetched[2], steps)
                if steps < 200 or steps % 100 == 0:
                    log.log('step {}, lr {}, '.format(steps, lr) + ', '.join([
                        '{}={:.4f}'.format(k, np.mean(predictions[k]))
                        for k in TRAIN_KEYS]))

                if steps % args.val_steps == 0:
                    results = validate(sess, output, ph, val_feed, val_pairs)
                    summary_writer.add_summary(tf.compat.v1.Summary(value=[
                        tf.compat.v1.Summary.Value(tag='val_' + k, simple_value=np.mean(v))
                        for k, v in results.items()]), steps)
                    log.log('validation; step={}{}'.format(steps, ''.join([
                        ', {}= {:.4f}({:.4f})'.format(k, np.mean(v), np.std(v))
                        for k, v in results.items()])))
                    if np.mean(results['dice_score1']) > best_dice:
                        best_dice = np.mean(results['dice_score1'])
                        saver.save(sess, os.path.join(model_prefix, 'model'),
                                   global_step=steps, write_meta_graph=False)
                        log.log('best dice {}, weights saved'.format(best_dice))

                if args.max_steps and steps >= args.max_steps:
                    saver.save(sess, os.path.join(model_prefix, 'model'),
                               global_step=steps, write_meta_graph=False)
                    break
        except KeyboardInterrupt:
            saver.save(sess, os.path.join(model_prefix, 'model'),
                       global_step=steps, write_meta_graph=False)
        finally:
            summary_writer.close()
            log.close()
    print('Finished.')


if __name__ == '__main__':
    main()
