## CISC-R + DAFormer: Semi-Supervised Semantic Segmentation with Active Learning

**Combining the CISC-R active learning strategy with DAFormer's domain-adaptive architecture for improved semantic segmentation.**

**Based on:**
- **DAFormer** by [Lukas Hoyer](https://lhoyer.github.io/), [Dengxin Dai](https://vas.mpi-inf.mpg.de/dengxin/), and [Luc Van Gool](https://scholar.google.de/citations?user=TwMib_QAAAAJ&hl=en)
  - **[[CVPR22 Paper]](https://arxiv.org/pdf/2111.14887.pdf)**
  - **[[Extension Paper]](https://arxiv.org/pdf/2304.13615.pdf)**
- **CISC-R**: Active learning framework for pseudo-label refinement

:bell: **Notes:**

* This project combines the CISC-R active learning framework with DAFormer's domain-adaptive semantic segmentation architecture.
* The implementation integrates pseudo-label refinement through confident instance selection with DAFormer's advanced network design.
* Experimental results and comparisons are under development.

## Overview

This project addresses **semi-supervised semantic segmentation** by combining two key innovations:

### 1. DAFormer Architecture
DAFormer improves domain-adaptive semantic segmentation through:
- **Transformer Encoder**: Advanced feature extraction with attention mechanisms
- **Multi-level Context-Aware Decoder**: Hierarchical feature fusion for improved segmentation
- **Training Strategies**: Rare Class Sampling, ImageNet Feature Distance (FD), and Learning Rate Warmup to stabilize training and prevent source domain overfitting

### 2. CISC-R Active Learning
CISC-R enhances semi-supervised learning through:
- **Confident Instance Selection**: Identifies high-confidence pseudo-labels for reliable training
- **Query Pool Optimization**: Selectively samples informative instances from unlabeled data
- **Iterative Refinement**: Multi-stage training that progressively improves model performance using both pseudo-labeled and reliably labeled data

### Combined Approach
The integration creates a powerful semi-supervised framework:
1. **Stage 1**: Train on labeled data only (supervised warmup)
2. **Stage 2**: Generate pseudo-labels on unlabeled data (self-training)
3. **Stage 3**: Select confident instances and query samples (CISC-R selection)
4. **Stage 4**: Train on selected confident samples (semi-supervised refinement)
5. **Stage 5**: Generate refined pseudo-labels with improved model
6. **Stage 6**: Final training on all unlabeled data with refined labels

## Experimental Results

**Benchmarks tested:** *To be completed*

**Quantitative Results:** *To be completed*

### Comparison with State-of-the-Art

| Task | Benchmark | Performance | Status |
|------|-----------|-------------|--------|
| Semi-supervised Segmentation | OpenEarthMap | TBD | In Progress |
| Domain Adaptation | SyntheWorld → OpenEarthMap | TBD | In Progress |
| | GTA → Cityscapes | TBD | Planned |
| | Synthia → Cityscapes | TBD | Planned |

### Qualitative Results

*Visualizations coming soon*

## Setup Environment

For this project, we used python 3.8.5. We recommend setting up a new virtual
environment:

```shell
python -m venv ~/venv/daformer
source ~/venv/daformer/bin/activate
```

In that environment, the requirements can be installed with:

```shell
pip install -r requirements.txt -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.3.7  # requires the other packages to be installed first
```

Please, download the MiT ImageNet weights (b3-b5) provided by [SegFormer](https://github.com/NVlabs/SegFormer?tab=readme-ov-file#training)
from their [OneDrive](https://connecthkuhk-my.sharepoint.com/:f:/g/personal/xieenze_connect_hku_hk/EvOn3l1WyM5JpnMQFSEO5b8B7vrHw9kDaJGII-3N9KNhrg?e=cpydzZ) and put them in the folder `pretrained/`.

## CISC-R Integration

This project integrates the CISC-R active learning framework into DAFormer. Key components:

### CISC-R Selector
Located in `mmseg/models/ciscr/`, the selector performs:
- **Confident Instance Selection**: Identifies high-confidence predictions on unlabeled data
- **Query Pool Selection**: Selects informative samples for potential labeling
- **Pseudo-label Filtering**: Removes unreliable pseudo-labels

### Multi-Stage Training Pipeline
The training script `train_ciscr.py` implements a 6-stage training process:
1. **Baseline Training**: Train on labeled data with DAFormer
2. **Initial Pseudo-labeling**: Generate pseudo-labels for unlabeled data
3. **Instance Selection**: Use CISC-R to identify confident instances
4. **Refinement Training**: Train on selected confident instances
5. **Refined Pseudo-labeling**: Generate improved pseudo-labels
6. **Final Training**: Train on all unlabeled data with refined labels

For more details, see the implementation in `train_ciscr.py` and `mmseg/models/ciscr/`.

## Inference Demo

*Demo scripts coming soon*

## Setup Datasets

### OpenEarthMap
*Instructions for setting up OpenEarthMap dataset - To be completed*

### SyntheWorld
*Instructions for setting up SyntheWorld dataset - To be completed*

### Cityscapes (Optional)
Please, download leftImg8bit_trainvaltest.zip and
gt_trainvaltest.zip from [here](https://www.cityscapes-dataset.com/downloads/)
and extract them to `data/cityscapes`.

### GTA (Optional)
Please, download all image and label packages from
[here](https://download.visinf.tu-darmstadt.de/data/from_games/) and extract
them to `data/gta`.

### Synthia (Optional)
Please, download SYNTHIA-RAND-CITYSCAPES from
[here](http://synthia-dataset.net/downloads/) and extract it to `data/synthia`.

The final folder structure should look like this:

```none
DAFormer
├── ...
├── data
│   ├── openearthmap
│   │   ├── images
│   │   ├── annotations
│   ├── syntheworld (optional)
│   │   ├── images
│   │   ├── annotations
│   ├── cityscapes (optional)
│   │   ├── leftImg8bit
│   │   │   ├── train
│   │   │   ├── val
│   │   ├── gtFine
│   │   │   ├── train
│   │   │   ├── val
│   ├── gta (optional)
│   │   ├── images
│   │   ├── labels
├── ...
```

## Training

### CISC-R Training
For semi-supervised semantic segmentation with active learning:

```shell
python train_ciscr.py configs/daformer/ciscr_syntheworld2oem_a999_daformer_mitb5_s0.py
```

This runs the 6-stage CISC-R training pipeline:
- **Stage 1**: Supervised training on labeled data
- **Stage 2**: Pseudo-label generation on unlabeled data
- **Stage 3**: Confident instance selection using CISC-R
- **Stage 4**: Semi-supervised training on refined data
- **Stage 5**: Refined pseudo-label generation
- **Stage 6**: Final training on all unlabeled data

**Configuration Guide:**
- Modify `configs/daformer/ciscr_*.py` files to adjust:
  - Learning rate (`lr`)
  - Batch size (`samples_per_gpu`)
  - Number of training iterations (`max_iters`)
  - Confidence thresholds (in CISC-R sections)

### DAFormer-only Training
For standard domain adaptation without CISC-R:

```shell
python run_experiments.py --config configs/daformer/gta2cs_uda_warm_fdthings_rcs_croppl_a999_daformer_mitb5_s0.py
```

*More training configurations and examples coming soon*

## Testing & Evaluation

### Testing CISC-R Trained Models
*Instructions for testing CISC-R trained models - To be completed*

### Testing DAFormer Models
Similarly, DAFormer models can be tested after the training has finished:

```shell
sh test.sh path/to/checkpoint_directory
```

The predictions are saved to `path/to/checkpoint_directory/preds`.

*More evaluation details coming soon*

## Model Checkpoints

*Checkpoint links and information to be added*

Planned checkpoints:
- CISC-R + DAFormer on SyntheWorld→OpenEarthMap
- CISC-R + DAFormer on GTA→Cityscapes
- DAFormer baseline models for comparison

## Framework Structure

This project is based on [mmsegmentation version 0.16.0](https://github.com/open-mmlab/mmsegmentation/tree/v0.16.0).
For more information about the framework structure and the config system,
please refer to the [mmsegmentation documentation](https://mmsegmentation.readthedocs.io/en/latest/index.html)
and the [mmcv documentation](https://mmcv.readthedocs.ihttps://arxiv.org/abs/2007.08702o/en/v1.3.7/index.html).

### Key Project Components

**DAFormer Architecture:**
* [configs/daformer/](configs/daformer/): Configuration files for DAFormer training
* [mmseg/models/backbones/mix_transformer.py](mmseg/models/backbones/mix_transformer.py): Mix Transformer encoder (MiT)
* [mmseg/models/decode_heads/daformer_head.py](mmseg/models/decode_heads/daformer_head.py): DAFormer decoder with context-aware feature fusion

**CISC-R Integration:**
* [train_ciscr.py](train_ciscr.py): Main training script with 6-stage CISC-R pipeline
* [mmseg/models/ciscr/](mmseg/models/ciscr/): CISC-R selector and utility modules
* [mmseg/datasets/ciscr_dataset.py](mmseg/datasets/ciscr_dataset.py): Dataset wrapper for CISC-R sampling

**Data Pipeline:**
* [mmseg/datasets/uda_dataset.py](mmseg/datasets/uda_dataset.py): UDA dataset with Rare Class Sampling
* [mmseg/models/uda/dacs.py](mmseg/models/uda/dacs.py): Domain adaptation loss functions

## Citations

If you use this project, please cite both the DAFormer and CISC-R works:

```bibtex
@InProceedings{hoyer2022daformer,
  title={{DAFormer}: Improving Network Architectures and Training Strategies for Domain-Adaptive Semantic Segmentation},
  author={Hoyer, Lukas and Dai, Dengxin and Van Gool, Luc},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={9924--9935},
  year={2022}
}

@Article{hoyer2024domain,
  title={Domain Adaptive and Generalizable Network Architectures and Training Strategies for Semantic Image Segmentation},
  author={Hoyer, Lukas and Dai, Dengxin and Van Gool, Luc},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (PAMI)}, 
  year={2024},
  volume={46},
  number={1},
  pages={220-235},
  doi={10.1109/TPAMI.2023.3320613}
}

@article{cisc2024,
  title={CISC-R: Confident Instance Selection and Refinement for Semi-Supervised Learning},
  author={*To be completed*},
  journal={*To be completed*},
  year={2024}
}
```

## Acknowledgements

This project builds upon and combines several open-source projects:

* [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) - The foundational segmentation framework
* [SegFormer](https://github.com/NVlabs/SegFormer) - MiT backbone pretrained weights
* [DAFormer](https://github.com/lhoyer/DAFormer) - Domain-adaptive semantic segmentation architecture
* [DACS](https://github.com/vikolss/DACS) - Domain adaptation training strategies

We thank all authors for making their work publicly available.

## License

This project is released under the [Apache License 2.0](LICENSE), while some 
specific features in this repository are with other licenses. Please refer to 
[LICENSES.md](LICENSES.md) for the careful check, if you are using our code for 
commercial matters.
