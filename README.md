<h1 align="center">AnyStitch: Generative Large Parallax Image Stitching</h1>
<p align="center"><strong>ACM Transactions on Graphics · SIGGRAPH Asia 2026</strong></p>
<p align="center">Zixuan Chen · Lingen Li · Junhao Zhuang · Ruikang Li · Tianfan Xue</p>
<p align="center">
  <a href="https://doi.org/10.1145/3842587">Paper</a> ·
  <a href="https://cecret3350.github.io/AnyStitch/">Project page</a> ·
  <a href="benchmarks/riswmr/">Benchmark &amp; results</a> ·
  <a href="#quick-start">Quick start</a>
</p>

| Input 1 | Input 2 (target view) | AnyStitch (paper) | AnyStitch v1 |
| :---: | :---: | :---: | :---: |
| ![First photograph of a cyclist mural](benchmarks/riswmr/inputs/biker_mural_1/candidate.jpg) | ![Second photograph of the mural](benchmarks/riswmr/inputs/biker_mural_1/reference.jpg) | ![Paper panorama](benchmarks/riswmr/ours_paper/biker_mural_1.png) | ![v1 panorama](benchmarks/riswmr/ours_v1/biker_mural_1.png) |

When the camera moves between shots, nearby objects shift against the background. AnyStitch uses estimated depth and camera poses to tell a diffusion model where each input image belongs in the panorama. It then generates overlapping patches outward from the center.

## 📣 Release notes

This is an **inference-only** release. Choose the entry point that matches your goal; both scripts require an explicit LoRA path.

| Goal | Entry point | Stitching LoRA |
| --- | --- | --- |
| Stitch new images with AnyStitch v1 | [stitch.py](stitch.py) | [anystitch_v1.safetensors][v1-lora] |
| Reproduce the paper results | [stitch_old.py](stitch_old.py) | [anystitch_paper.safetensors][paper-lora] |

The updated pipeline resizes the source photographs with Lanczos before geometry estimation, uses each view's own camera intrinsics, and generates rectangular windows when the canvas is narrower or shorter than 1024 pixels. Its results are **not** expected to match the historical PNGs.

## 🌉 Benchmark and results

The [RISWMR subset](benchmarks/riswmr/) contains 14 two-view scenes from [*Robust Image Stitching with Multiple Registrations*](https://openaccess.thecvf.com/content_ECCV_2018/papers/Charles_Herrmann_Robust_image_stitching_ECCV_2018_paper.pdf). Browse the [input pairs](benchmarks/riswmr/inputs/), [paper panoramas](benchmarks/riswmr/ours_paper/), and [v1 panoramas](benchmarks/riswmr/ours_v1/). Both output folders use the same scene filenames. Each `reference.*` is a second input photograph, not a ground-truth panorama.

## Quick start

### 1. Install

From the root of **this checkout** (the directory containing `stitch.py`), create a fresh Linux environment with an NVIDIA GPU. For the CUDA 12.4 / PyTorch 2.6 setup:

```bash
conda create -n anystitch python=3.11 -y
conda activate anystitch
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'torch==2.6.0' 'torchvision==0.21.0' \
  'depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@ed6989a23cd389e975ed9f7cbd7385396e6d867e' -e .
```

### 2. Prepare weights

| Component | Weights |
| --- | --- |
| Depth and camera poses | [DA3NESTED-GIANT-LARGE](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE), not the 1.1 variant |
| Text encoder and VAE | [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) |
| Transformer and tokenizer | [FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) |
| Stitching LoRA | Download [AnyStitch v1 (675 MB)][v1-lora] or [the paper checkpoint (169 MB)][paper-lora] from Google Drive and pass the downloaded file via `--lora`. |

[v1-lora]: https://drive.google.com/file/d/1Dyl7JsMjekCJSVea-oZmKhwawATSZhSu/view?usp=sharing
[paper-lora]: https://drive.google.com/file/d/1wEEZ57VFEAePuEhIAHIClJsE2ghzJU4-/view?usp=sharing

Base models are fetched on first use and may require model access. To run offline, populate the caches first: `DIFFSYNTH_MODEL_BASE_PATH` points to the directory containing `black-forest-labs/`, and `DA3_CACHE_DIR` points to the Hugging Face cache for DA3. Then set `DIFFSYNTH_SKIP_DOWNLOAD=true` and `HF_HUB_OFFLINE=1`.

### 3. Stitch a scene

Try the two photographs shown above. Replace the LoRA path with your local file:

```bash
python stitch.py --riswmr --only biker_mural_1 \
  --lora /path/to/anystitch_v1.safetensors --output results/v1-demo
```

Open `results/v1-demo/biker_mural_1.png`. For your own scene, put at least two overlapping photographs of the same dimensions in one directory, named in camera order (for example, `000.jpg`, `001.jpg`). Choose a fresh output directory outside the inputs:

```bash
python stitch.py --scene photos/my_scene --lora /path/to/anystitch_v1.safetensors \
  --projection rectilinear --target-view last --intermediates --output results/my_run
```

The final panorama is `results/my_run/my_scene.png`. With `--intermediates`, the sibling `my_scene/` directory also contains the pre-stitch, each source view's projections, and a running panorama after every patch. Custom scenes default to a cylindrical projection and an average camera. Use `--projection equirectangular` for ERP, or `python stitch.py --help` for all choices.

### Run the RISWMR benchmark

Choose the command for the release you want to reproduce. The benchmark preset uses the last camera, rectilinear projection, center-first generation, 40 diffusion steps, panorama seed 219, and the recorded per-scene geometry seeds.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset DIFFSYNTH_ATTENTION_IMPLEMENTATION
python stitch_old.py --riswmr --lora /path/to/anystitch_paper.safetensors --output results/paper
python stitch.py --riswmr --lora /path/to/anystitch_v1.safetensors --output results/v1
```

For pixel-level comparisons, match the reference environment: NVIDIA A800, Python 3.11.13, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, xFormers 0.0.29, transformers 4.57.6, NumPy 1.26.4, Pillow 11.3.0, and OpenCV 5.0.0. The quick-start install is not a full environment lockfile.

## Acknowledgements

AnyStitch uses [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) for geometry and [FLUX.2-klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) for generation. The inference runtime is adapted from [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). See [LICENSE](LICENSE) for code licensing; the model weights and benchmark photographs retain their respective terms.

## Citation

```bibtex
@article{chen2026anystitch,
  title   = {{AnyStitch}: Generative Large Parallax Image Stitching},
  author  = {Chen, Zixuan and Li, Lingen and Zhuang, Junhao and Li, Ruikang and Xue, Tianfan},
  journal = {ACM Transactions on Graphics},
  year    = {2026},
  doi     = {10.1145/3842587}
}
```
