"""Stitch photographs with DA3 geometry and a FLUX.2-klein stitching LoRA."""
import argparse
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", type=Path, help="Directory of images in camera order (sorted by filename)")
    source.add_argument("--riswmr", action="store_true", help="Use the bundled test inputs and geometry seeds")
    p.add_argument("--only", nargs="+", metavar="SCENE", help="Subset of --riswmr scenes")
    p.add_argument("--lora", required=True, type=Path, help="Path to the stitching LoRA (.safetensors)")
    p.add_argument("--output", required=True, type=Path, help="Directory for <scene>.png")
    p.add_argument("--projection", choices=("rectilinear", "cylindrical", "vertical_plane", "pushbroom"))
    p.add_argument("--target-view", choices=("first", "last", "avg"))
    p.add_argument("--geometry-seed", type=int, help="Override the DA3 seed; separate from the diffusion seed")
    p.add_argument("--seed", type=int, default=219, help="Panorama noise seed (default: 219)")
    p.add_argument("--canvas-multiplier", type=int, choices=(1, 2), default=1)
    p.add_argument("--intermediates", action="store_true", help="Also save projections, pre-stitch and every patch panorama")
    args = p.parse_args()
    if args.only and not args.riswmr:
        p.error("--only requires --riswmr")
    if not args.lora.is_file():
        p.error(f"LoRA does not exist: {args.lora}")
    return args


def load_models(lora):
    import torch
    from depth_anything_3.api import DepthAnything3
    from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
    from diffsynth.utils.model_cache import get_da3_cache_dir

    geometry = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE", cache_dir=get_da3_cache_dir())
    klein = "black-forest-labs/FLUX.2-klein-9B"
    base = "black-forest-labs/FLUX.2-klein-base-9B"
    pipe = Flux2ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cpu",
        model_configs=[
            ModelConfig(model_id=klein, origin_file_pattern="text_encoder/*.safetensors"),
            ModelConfig(model_id=base, origin_file_pattern="transformer/*.safetensors"),
            ModelConfig(model_id=klein, origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
        ],
        tokenizer_config=ModelConfig(model_id=base, origin_file_pattern="tokenizer/"),
    )
    pipe.load_lora(pipe.dit, str(lora))
    return geometry, pipe


def save_projections(groups, directory):
    import numpy as np
    from PIL import Image

    for tag, projections in zip(("median", "depth"), groups):
        for i, image in enumerate(projections):
            Image.fromarray(image).save(directory / f"{tag}-{i:02d}.png")
    depth = groups[1]
    total = np.zeros_like(depth[0], dtype=np.float32)
    count = np.zeros(depth[0].shape[:2], dtype=np.float32)
    for image in depth:
        valid = image.sum(axis=2) > 0
        total[valid] += image[valid].astype(np.float32)
        count[valid] += 1
    valid = count > 0
    rgb = np.zeros_like(depth[0])
    rgb[valid] = np.clip(total[valid] / count[valid, None], 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(directory / "pre-stitch.png")


def main():
    args = arguments()
    root = (Path(__file__).resolve().parent / "benchmarks/riswmr").resolve()
    output = args.output.resolve()
    if output == root or root in output.parents:
        raise SystemExit("Choose an output directory outside the bundled benchmark.")
    if args.riswmr:
        inputs = {p.name: p for p in sorted((root / "inputs").iterdir()) if p.is_dir()}
        if args.only and set(args.only) - inputs.keys():
            raise SystemExit(f"Unknown scene(s): {sorted(set(args.only) - inputs.keys())}")
        scenes = [inputs[n] for n in (args.only or inputs)]
    else:
        scenes = [args.scene.resolve()]
    for scene in scenes:
        if not scene.is_dir():
            raise SystemExit(f"Missing scene directory: {scene}")
        if output == scene.resolve() or scene.resolve() in output.parents:
            raise SystemExit("Choose an output directory outside the input scene.")
        if (output / f"{scene.name}.png").exists():
            raise SystemExit(f"Output already exists for {scene.name}; use a fresh output directory.")
    import torch
    from stitching.legacy.generation import generate
    from stitching.legacy.geometry import estimate_views, project_views

    da3, pipe = load_models(args.lora)
    output.mkdir(exist_ok=True, parents=True)
    geometry_seeds = {"plant_1": 0, "graffiti_building_1": 79, "no_contractor_parking_1": 159}
    mode = args.projection or ("rectilinear" if args.riswmr else "cylindrical")
    target = args.target_view or ("last" if args.riswmr else "avg")
    for scene in scenes:
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        paths = sorted(p for p in scene.iterdir() if p.is_file()
                       and p.suffix.lower() in extensions and not p.name.startswith("."))
        if len(paths) < 2:
            raise SystemExit(f"Expected at least two input images in {scene}")
        seed = args.geometry_seed
        if seed is None and args.riswmr:
            seed = geometry_seeds.get(scene.name, 151)
        print(f"Stitching {scene.name}: {len(paths)} views, DA3 seed={seed}, panorama seed={args.seed}", flush=True)
        da3.to(device="cuda")
        pipe.to(device="cpu")
        if seed is not None:
            torch.manual_seed(seed)
        views = estimate_views(paths, da3)
        if views[0].rgb.shape[:2] != views[1].rgb.shape[:2]:
            print(f"Skipping {scene.name}: the first two views have different dimensions.")
            continue
        images, maps, size, projections = project_views(views, mode, target, args.canvas_multiplier)
        temp = output / scene.name if args.intermediates else None
        if temp is not None:
            temp.mkdir(exist_ok=True)
            save_projections(projections, temp)
        del projections, views
        da3.to(device="cpu")
        pipe.to(device="cuda")
        generate(pipe, images, maps, size, args.seed, output / f"{scene.name}.png", temp)


if __name__ == "__main__":
    main()
