# ComE: Companion Encoder for Unsupervised Cross-Modal 3D Medical Image Registration

Official TensorFlow implementation and pretrained models for:

> Wei X., Ying Y., Li X., Ni M., Liu T., Luo J., Xu Y.  
> **Companion Encoder for Unsupervised Cross-Modal Medical Image Registration.**  
> *Pattern Recognition*, 2026, 115555.  
> DOI: [10.1016/j.patcog.2026.115555](https://doi.org/10.1016/j.patcog.2026.115555)

ComE performs registration in two stages:

1. `train_affine.py` estimates a global affine transformation.
2. `train_deformable.py` estimates a dense deformation field after affine alignment.

## Installation

The released code was tested with Python 3.8, TensorFlow 2.6.0. A GPU is strongly recommended because the model
processes full `128 x 128 x 128` volumes.

Create an isolated environment and install the tested dependency versions:

```bash
conda create -n come python=3.8 -y
conda activate come
python3 -m pip install -r requirements.txt
```

## Repository structure

```text
ComE_release/
├── README.md                          Project documentation
├── requirements.txt                  Tested Python dependency versions
├── train_affine.py                    Stage-1 training and validation entry point
├── train_deformable.py                Stage-2 training and validation entry point
├── recursive_cascaded_networks_*.py   Affine and deformable ComE models
├── base_networks.py                   Encoders and registration stems
├── spatial_transformer.py             Spatial transformation layer
├── similarity_losses.py               Optional Local NCC fine-tuning loss
├── local_context_norm.py              Context-normalisation layer
├── data_util/brain_dataset.py          HDF5 dataset reader and pair construction
├── datasets_multimodality/            Dataset configurations and examples
│   ├── affine.json                    Stage-1 affine dataset configuration
│   ├── deformable.json                Stage-2 deformable dataset configuration
│   └── example/                       Example HDF5 volumes for both stages
├── augflows/                           Random transforms used by the RTCC loss
└── weights/                             Released affine and deformable checkpoints
```



## Quick start

Run commands from the repository root. Small example datasets are included.

The default dataset configurations are `datasets_multimodality/affine.json` for
stage 1 and `datasets_multimodality/deformable.json` for stage 2. Example HDF5 files
follow the pattern `<stage>_<modality>_<split>.h5`, such as
`affine_T1_train.h5` and `deformable_T2_val.h5`.

Evaluate the released checkpoints:

```bash
python3 train_affine.py -g 0 -c weights/affine/model --validate
python3 train_deformable.py -g 0 -c weights/deformable/model --validate
```

Train both stages on the included examples:

```bash
python3 train_affine.py -g 0
python3 train_deformable.py -g 0
```

Both model classes also expose `local_ncc_loss(fixed, moving, window_size=16)`
for a separate Local NCC fine-tuning phase. The default training path continues to
use the global Pearson-correlation `similarity_loss`; no automatic loss cascade or
switching schedule is applied.

Run `python3 train_affine.py --help` or `python3 train_deformable.py --help` for the complete command-line option list.

## Citation

```bibtex
@article{wei2026come,
  title   = {Companion Encoder for Unsupervised Cross-Modal Medical Image Registration},
  author  = {Wei, X. and Ying, Y. and Li, X. and Ni, M. and Liu, T. and Luo, J. and Xu, Y.},
  journal = {Pattern Recognition},
  year    = {2026},
  pages   = {115555},
  doi     = {10.1016/j.patcog.2026.115555}
}
```
