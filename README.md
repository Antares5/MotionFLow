<div align="center">

<h1>MotionFlow: Text-Driven Emotion-Controllable Human Motion Generation via Conditional Flow Matching</h1>

<div>
    Tuo Hao&emsp;
    Puyuan Guo&emsp;
    Bingsong Bai&emsp;
    Keqin Tang&emsp;
    Wenxin Fu&emsp;
</div>
<div>
    Yingming Gao&emsp;
    Ya Li<sup>+</sup>
</div>
<div>
    Beijing University of Posts and Telecommunications
</div>
<div>
    <sup>+</sup>corresponding author
</div>

<table>
<tr>
    <td align='center' width='24%'>the man throws out a ball angrily.</td>
    <td align='center' width='24%'>a person is walking happily forward.</td>
    <td align='center' width='24%'>a person jogs clockwise in a circle.</td>
    <td align='center' width='24%'>a person spins quickly and takes off running.</td>
</tr>
<tr>
    <td><img src="gallery/gen_00.gif" width="100%"/></td>
    <td><img src="gallery/gen_01.gif" width="100%"/></td>
    <td><img src="gallery/gen_02.gif" width="100%"/></td>
    <td><img src="gallery/gen_03.gif" width="100%"/></td>
</tr>
</table>

This repository contains the official implementation of _MotionFlow: Text-Driven Emotion-Controllable Human Motion Generation via Conditional Flow Matching_.

---

<h4 align="center">
  <a href="" target='_blank'>[Project Page]</a> •
  <a href="" target='_blank'>[arXiv]</a>
</h4>
</div>

## Updates

[10/2025] Code will release for text-driven motion generation.

[18/9/2025] Paper submitted to ICASSP 2026.

## Text-driven Motion Generation

<!-- TOC -->

- [Installation](#installation)
- [Train](#train)
- [Evaluation](#evaluation)

<!-- TOC -->

### Installation

<!-- TOC -->

- [Requirements](#requirements)
- [Prepare environment](#prepare-environment)
- [Data Preparation](#data-preparation)

<!-- TOC -->

#### Requirements

- Linux
- Python 3.9
- PyTorch .
- CUDA 10.2+
- GCC 5+
- [MMCV](https://github.com/open-mmlab/mmcv) (Please install mmcv-full>=1.3.17,<1.6.0 for GPU)

#### Prepare environment

a. Create a conda virtual environment and activate it.

```shell
conda create -n motionflow python=3.9 -y
conda activate motionflow
```

b. Install PyTorch and torchvision following the [official instructions](https://pytorch.org/).
```shell
conda install pytorch={torch_version} torchvision cudatoolkit={cu_version} -c pytorch
```
Please replace `{cu_version}` and `{torch_version}` in the url to your desired one.

c. Build mmcv-full
```shell
pip install "mmcv-full>=1.3.17,<=1.5.3" -f https://download.openmmlab.com/mmcv/dist/{cu_version}/{torch_version}/index.html
```
Please replace `{cu_version}` and `{torch_version}` in the url to your desired one.

See [here](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) for different versions of MMCV compatible to different PyTorch and CUDA versions.
For more version download link, refer to [openmmlab-download](https://download.openmmlab.com/mmcv/dist/index.html).


d. Install other requirements

```shell
pip install -r requirements.txt
```

#### Data Preparation

a. Download datasets

For both the [HumanML3D](https://github.com/EricGuo5513/HumanML3D) dataset and the [EmotionalT2M] dataset, you could find the details as well as download link.

b. Download pretrained weights for evaluation

We use the same evaluation protocol as [this repo](https://github.com/EricGuo5513/text-to-motion). You should download pretrained weights of the contrastive models in [t2m]() for calculating FID and precisions. To dynamically estimate the length of the target motion, `length_est_bigru` and [Glove data](https://drive.google.com/drive/folders/1qxHtwffhfI4qMwptNW6KJEDuT6bduqO7?usp=sharing) are required.

c. Download pretrained weights for **MotionFlow**

The pretrained weights for our proposed MotionFlow can be downloaded from [here]()


Download the above resources and arrange them in the following file structure:

```text
MotionFlow
├── checkpoints
│   ├── emot2m
│   │   └── emot2m_motionflow
│   │       ├── meta
│   │       │   ├── mean.npy
│   │       │   └── std.npy
│   │       ├── model
│   │       │   └── latest.tar
│   │       └── opt.txt
│   └── t2m
│       └── t2m_motionflow
│           ├── meta
│           │   ├── mean.npy
│           │   └── std.npy
│           ├── model
│           │   └── latest.tar
│           └── opt.txt
└── data
    ├── glove
    │   ├── our_vab_data.npy
    │   ├── our_vab_idx.pkl
    │   └── out_vab_words.pkl
    ├── pretrained_models
    │   ├── kit
    │   │   └── text_mot_match
    │   │       └── model
    │   │           └── finest.tar
    │   └── t2m
    │   │   ├── text_mot_match
    │   │   │   └── model
    │   │   │       └── finest.tar
    │   │   └── length_est_bigru
    │   │       └── model
    │   │           └── finest.tar
    ├── HumanML3D
    │   ├── new_joint_vecs
    │   │   └── ...
    │   ├── new_joints
    │   │   └── ...
    │   ├── texts
    │   │   └── ...
    │   ├── Mean.npy
    │   ├── Std.npy
    │   ├── test.txt
    │   ├── train_val.txt
    │   ├── train.txt
    │   └── val.txt
    └── EmoT2M
        ├── new_joint_vecs
        │   └── ...
        ├── texts
        │   └── ...
        ├── Mean.npy
        ├── Std.npy
        ├── test.txt
        ├── train_val.txt
        ├── train.txt
        └── val.txt
```

### Train

You can run the training code like:
```shell
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
    python -u tools/train.py \
        --name t2m_motionflow \
        --batch_size 128 \
        --times 25 \
        --num_epochs 100 \
        --dataset_name t2m \
        --is_vec True \
        --num_layers 8 \
        --loss_type l1 \
        --mask_type src \
         --lr_ratio 0.5 \
        --gpu_id 1
```

### Evaluation

```shell
python -u tools/evaluation.py checkpoints/t2m/t2m_motionflow/opt.txt GPU_ID
```

## Citation

Citation information will be released after paper uploaded to arXiv.

## Acknowledgements

We sincerely thank the open-sourcing of these works where our code is based on:

[MotionDiffuse](https://github.com/mingyuan-zhang/MotionDiffuse/tree/main), [MDM](https://github.com/GuyTevet/motion-diffusion-model/tree/main), [Guided-Diffusion](https://github.com/openai/guided-diffusion) and [flow_matching](https://github.com/facebookresearch/flow_matching)