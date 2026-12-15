"""Dataset reader for the ComE release.

The data are stored in HDF5 files, one group per volume, with the fields

    volume          [D, H, W]            image, intensities in [0, 255]
    segmentation    [D, H, W]            optional, label map of the validation subjects
    W, b            [1, 3, 3] / [1, 3]  affine matrix delta and translation stored
                                         with the stage-2 data

A dataset config (see `datasets_multimodality/affine.json`) maps a
modality name to a file and lists the (fixed, moving) subsets:

    {
      "files":   {"T1": {"path": ".../affine_T1_train.h5"}, ...},
      "subsets": {"train": [["T1/1", "T1/100", ...], ["T2/1", "T2/100", ...]],
                  "val":   [[...], [...]]},
      "image_size": [128, 128, 128]
    }
"""
import json
import os

import h5py


class Split:
    TRAIN = 'train'
    VALID = 'val'


def resolve(path, root=''):
    """Absolute paths are used as they are, relative ones are taken from `root`."""
    if root and not os.path.isabs(path):
        return os.path.join(root, path)
    return path


class Hdf5Reader:
    """Lazy reader of one HDF5 file; data are only read when they are used."""

    def __init__(self, path):
        self.file = h5py.File(path, 'r')

    def __getitem__(self, key):
        data = {}
        group = self.file[key]
        for k in group:
            data[k] = group[k]
        for k, v in group.attrs.items():
            data[k] = v
        return data


class FileManager:
    def __init__(self, files, root=''):
        self.files = dict([(k, Hdf5Reader(resolve(v['path'], root))) for k, v in files.items()])

    def __getitem__(self, key):
        p = key.find('/')
        if key[:p] not in self.files:
            raise KeyError('{} not found'.format(key))
        ret = self.files[key[:p]][key[p + 1:]]
        return ret


class Dataset:
    """Pairs a fixed and a moving modality.

    pair_strategy:
        'align' -- pair the i-th subject of both modalities (cross-modality pairs of
                   the same anatomy; used for training ComE)
        'full'  -- all pairs (i, j)
    """

    def __init__(self, split_path, pair_strategy='full', root=''):
        with open(split_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        # default root: the folder that contains the folder of the config file
        data_root = root or os.path.dirname(os.path.dirname(os.path.abspath(split_path)))
        self.files = FileManager(config['files'], data_root)
        self.pair_strategy = pair_strategy
        self.image_size = config.get('image_size', [128, 128, 128])

        self.subset = {}
        for k, v in config['subsets'].items():
            self.subset[k] = {}
            for modality_list in v:
                modality = modality_list[0].split('/')[0]
                self.subset[k][modality] = {}
                for entry in modality_list:
                    self.subset[k][modality][entry] = self.files[entry]

    @staticmethod
    def get_pairs(data1, data2, pair_strategy='full'):
        if pair_strategy not in ('align', 'full'):
            raise ValueError('unsupported pair strategy: ' + pair_strategy)
        pairs = []
        for i, d1 in enumerate(data1):
            for j, d2 in enumerate(data2):
                if pair_strategy == 'full' or i == j:
                    pairs.append((d1, d2))
        return pairs

    def pairs(self, split, pair_strategy=None):
        """Return the list of (fixed, moving) pairs of a split.

        `split` is one of `Split.TRAIN` or `Split.VALID`.
        """
        pair_strategy = pair_strategy or self.pair_strategy
        modalities = list(self.subset[split].values())
        return self.get_pairs(
            list(modalities[0].values()),
            list(modalities[1].values()),
            pair_strategy=pair_strategy)
