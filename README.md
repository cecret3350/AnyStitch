<h1 align="center">AnyStitch: Generative Large Parallax Image Stitching</h1>

<p align="center"><strong>SIGGRAPH Asia 2026 · ACM Transactions on Graphics</strong></p>

<p align="center">
  <a href="https://cecret3350.github.io/">Zixuan Chen</a><sup>1</sup> ·
  <a href="https://lg-li.github.io/">Lingen Li</a><sup>1</sup> ·
  <a href="https://zhuang2002.github.io/">Junhao Zhuang</a><sup>2</sup> ·
  <a href="https://lyricccco.github.io/">Ruikang Li</a><sup>1</sup> ·
  <a href="https://tianfan.info/">Tianfan Xue</a><sup>1,3,4</sup>
  <br>
  <sup>1</sup>The Chinese University of Hong Kong · <sup>2</sup>Tsinghua University<br>
  <sup>3</sup>Shanghai AI Laboratory · <sup>4</sup>CPII under InnoHK
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3842587"><img src="https://img.shields.io/badge/Paper-ACM%20TOG-9c3540" alt="Read the paper on ACM"></a>
  <a href="https://arxiv.org/abs/2611.37898"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Read the paper on arXiv"></a>
  <a href="https://cecret3350.github.io/AnyStitch/"><img src="https://img.shields.io/badge/Project%20Page-17685b" alt="Project Page"></a>
  <a href="#checkpoints"><img src="https://img.shields.io/badge/Weights-Paper%20%26%20v1-34578a" alt="Download the paper and v1 checkpoints"></a>
  <a href="https://drive.google.com/file/d/1ANwKvcfJ5xPwu9cyQu_lSBRCDi1VAU3c/view?usp=sharing"><img src="https://img.shields.io/badge/Data-Google%20Drive-78539b" alt="Download the AnyStitchSyn training data from Google Drive"></a>
</p>

![Two Sydney Opera House photos stitched from either camera viewpoint, followed by panoramas of a pavilion from five views and a residential street from 22 views.](docs/assets/teaser.webp)

<p align="center"><em>From top to bottom, the paper shows a two-view rectilinear panorama, a five-view cylindrical panorama, and a 22-view street panorama with parallel projection.</em></p>

**AnyStitch** stitches overlapping photos into a panorama from a viewpoint you choose, whether the camera rotates in place or moves between shots. A 3D feed-forward model estimates a depth map and a camera pose for each photo. We use these estimates to project the photos into the target view, then generate the panorama patch by patch with a diffusion model.

## 📣 News

- **November 29, 2026** · We released [AnyStitch v1](stitch.py), an improved version with several bug fixes. To reproduce the results in the paper, use [`stitch_old.py`](stitch_old.py) with the [paper checkpoint][paper-lora].

## 📝 To-do list

- [ ] Release a cleaned-up version of the training code. (Want a peek before the cleanup? Grab a coffee and explore the [`bk` branch](https://github.com/cecret3350/AnyStitch/tree/bk) ☕)
- [ ] Release the code for stitching extremely large panoramas. For our [104.47 MP Shenzhen demo](https://cecret3350.github.io/AnyStitch/#shenzhen-demo), we stitched 23 views using a more involved two-stage pipeline.
- [ ] Support more 3D reconstruction methods, including [VGGT-Omega](https://github.com/facebookresearch/vggt-omega), [Glob3R](https://github.com/aigc3d/Glob3R), and [COLMAP](https://github.com/colmap/colmap).

## Quick start

### Installation

On Linux with an NVIDIA GPU, clone the repository and install the CUDA 12.4 / PyTorch 2.6 environment.

```bash
git clone --branch main https://github.com/cecret3350/AnyStitch.git
cd AnyStitch

conda create -n anystitch python=3.11 -y
conda activate anystitch
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'torch==2.6.0' 'torchvision==0.21.0' \
  'depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@ed6989a23cd389e975ed9f7cbd7385396e6d867e' -e .
```

### Checkpoints

Download the stitching LoRA that matches your task. Both scripts take its local file path via `--lora`.

| Task | Inference script | Download |
| --- | --- | --- |
| Stitch new photos | [`stitch.py`](stitch.py) | [AnyStitch v1 · 675 MB][v1-lora] |
| Reproduce paper results | [`stitch_old.py`](stitch_old.py) | [Paper checkpoint · 169 MB][paper-lora] |

The scripts fetch three base models on first use. Geometry uses [DA3NESTED-GIANT-LARGE](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE) (the original checkpoint). The text encoder and VAE come from [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B), and the transformer and tokenizer come from [FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B).

<details>
<summary>Model downloads and offline use</summary>

FLUX weights download from ModelScope by default. To use Hugging Face for FLUX, set `DIFFSYNTH_DOWNLOAD_SOURCE=huggingface` before the first run and ensure your account has access to the linked models. DA3 downloads from Hugging Face.

For offline inference, populate both caches first. Set `DIFFSYNTH_MODEL_BASE_PATH` to the directory containing `black-forest-labs/` and `DA3_CACHE_DIR` to the Hugging Face cache containing DA3, then set `DIFFSYNTH_SKIP_DOWNLOAD=true` and `HF_HUB_OFFLINE=1`.

</details>

### Stitch a sample

Run v1 on the two photos in the bundled [cyclist mural scene](benchmarks/riswmr/inputs/biker_mural_1/). Replace the example LoRA path with the file you downloaded.

```bash
python stitch.py --riswmr --only biker_mural_1 \
  --lora /path/to/anystitch_v1.safetensors --output results/v1-demo
```

Open `results/v1-demo/biker_mural_1.png` and compare it with the [bundled v1 panorama](benchmarks/riswmr/ours_v1/biker_mural_1.png).

### Stitch your own photos

Put at least two overlapping photos of the same aspect ratio in one folder. Name them in camera order (`000.jpg`, `001.jpg`, …) and choose a fresh output directory outside the input folder.

```bash
python stitch.py --scene photos/my_scene --lora /path/to/anystitch_v1.safetensors \
  --projection rectilinear --target-view last --intermediates --output results/my_run
```

This writes `results/my_run/my_scene.png` from the last camera’s viewpoint. With `--intermediates`, `results/my_run/my_scene/` also contains the per-view projections, the pre-stitch, and the panorama after each patch. By default, custom scenes use a cylindrical projection and an average camera pose. For a spherical panorama, use `--projection equirectangular`. Run `python stitch.py --help` for all options.

## Training data

**AnyStitchSyn** contains 2,191 training pairs rendered from 950 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) scenes using 3D Gaussian splatting. For each pair, we translate and rotate the camera between two views to create parallax. We then render ground-truth panoramas from a pose halfway between the two input poses in rectilinear, cylindrical, and equirectangular projections.

![Figure 5 from the paper. A floor plan shows the two input camera poses and the target pose. Next to it are the two RGB and depth pairs and the ground-truth panorama in each projection.](docs/assets/training-data.webp)

You can download the training data from [Google Drive](https://drive.google.com/file/d/1ANwKvcfJ5xPwu9cyQu_lSBRCDi1VAU3c/view?usp=sharing). The archive opens directly into three projection directories. This example shows one sample after extraction into a directory named `training_data/`.

```text
training_data/
├── equirectangular_hr/
│   └── 0001_839920/
│       ├── 0001_839920_118_01_A.png
│       ├── 0001_839920_118_01_B.png
│       ├── 0001_839920_118_01_C.npy
│       └── 0001_839920_118_01_GT_crop_C.png
├── cylindrical_hr/
│   └── 0001_839920/
│       └── 0001_839920_118_01_cylindrical_GT_crop_C.png
└── rectilinear_hr/
    └── 0001_839920/
        └── 0001_839920_118_01_rectilinear_GT_crop_C.png
```

Match files across directories by scene and sample ID. All three projections share the two input images (`_A.png` and `_B.png`) under `equirectangular_hr/`. The accompanying `_C.npy` stores the sample geometry. Each projection directory supplies its own cropped ground-truth target (`*_GT_crop_C.png`).

## Test data

The **AnyStitchSyn** test set contains 100 image pairs from 50 held-out InteriorGS scenes. Each pair has a ground-truth panorama in rectilinear projection. You can download the test data from [Google Drive](https://drive.google.com/file/d/1928IBUaLjKEYJEunYQYNUzikwSaWTz7r/view?usp=drive_link).

## Benchmark results

The bundled [RISWMR subset](benchmarks/riswmr/) contains 14 two-view scenes from [*Robust Image Stitching with Multiple Registrations*](https://openaccess.thecvf.com/content_ECCV_2018/papers/Charles_Herrmann_Robust_image_stitching_ECCV_2018_paper.pdf). In each [input pair](benchmarks/riswmr/inputs/), `reference.*` is the second photograph and sets the target viewpoint for this benchmark. The [paper](benchmarks/riswmr/ours_paper/) and [v1](benchmarks/riswmr/ours_v1/) result folders use matching scene filenames.

| Paper checkpoint · cyclist mural | AnyStitch v1 · cyclist mural |
| :---: | :---: |
| ![Paper panorama of the cyclist mural](benchmarks/riswmr/ours_paper/biker_mural_1.png) | ![v1 panorama of the same mural](benchmarks/riswmr/ours_v1/biker_mural_1.png) |

<details>
<summary>Reproduce the 14-scene benchmark</summary>

Select the command for the checkpoint you downloaded. The preset uses the last camera, rectilinear projection, center-first generation, 40 diffusion steps, panorama seed 219, and the recorded per-scene geometry seeds.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset DIFFSYNTH_ATTENTION_IMPLEMENTATION

# Paper checkpoint
python stitch_old.py --riswmr --lora /path/to/anystitch_paper.safetensors --output results/paper

# AnyStitch v1
python stitch.py --riswmr --lora /path/to/anystitch_v1.safetensors --output results/v1
```

For pixel-level comparisons, match the reference environment. The saved results use an NVIDIA A800, Python 3.11.13, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, xFormers 0.0.29, transformers 4.57.6, NumPy 1.26.4, Pillow 11.3.0, and OpenCV 5.0.0. The quick-start installation pins only a subset of these versions.

</details>

## Acknowledgements

AnyStitch uses [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) for geometry and [FLUX.2-klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) for generation. The inference runtime is adapted from [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). See [LICENSE](LICENSE) for code licensing. Model weights and benchmark photographs retain their respective terms.

## Citation

```bibtex
@article{chen2026anystitch,
  title    = {{AnyStitch}: Generative Large Parallax Image Stitching},
  author   = {Chen, Zixuan and Li, Lingen and Zhuang, Junhao and Li, Ruikang and Xue, Tianfan},
  journal  = {ACM Transactions on Graphics},
  volume   = {45},
  number   = {6},
  articleno = {264},
  year     = {2026},
  doi      = {10.1145/3842587}
}
```

[v1-lora]: https://drive.google.com/file/d/1Dyl7JsMjekCJSVea-oZmKhwawATSZhSu/view?usp=sharing
[paper-lora]: https://drive.google.com/file/d/1wEEZ57VFEAePuEhIAHIClJsE2ghzJU4-/view?usp=sharing
