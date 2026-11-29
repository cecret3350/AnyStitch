"""Center-first diffusion with linear overlap blending in RGB and latent space."""
import torch
from torchvision.utils import save_image
from .geometry import align16

PATCH, STRIDE, LATENT_SCALE = 1024, 768, 16
PROMPT = "Stitch input figures. Generated results must be natural and seamless."


def center_first(length, window):
    starts = list(range(0, length - window + 1, STRIDE))
    if starts[-1] != length - window:
        starts.append(length - window)
    mid = len(starts) // 2
    return starts[mid:] + starts[:mid][::-1]


def blend_mask(h, w):
    def axis(n):
        return 1 - torch.linspace(-1, 1, n, device="cuda", dtype=torch.float32).abs()
    y = axis(h)
    return torch.outer(y, y if w == h else axis(w)).clamp(min=1e-3)


def generate(pipe, images, maps, size, seed, output, intermediate=None):
    out_w, out_h = size
    w, h = align16(out_w), align16(out_h)
    if min(w, h) > PATCH:
        out_w, out_h = w, h
    pw, ph = min(w, PATCH), min(h, PATCH)
    lw, lh = w // LATENT_SCALE, h // LATENT_SCALE
    weights = torch.zeros(h, w, device="cuda")
    latent_weights = torch.zeros(lh, lw, device="cuda")
    pixels = torch.zeros(1, 3, h, w, device="cuda", dtype=torch.float32)
    latent = torch.zeros(1, 128, lh, lw, device="cuda", dtype=torch.float32)
    memory = latent.clone()
    rgb_mask, latent_mask = blend_mask(ph, pw), blend_mask(ph // LATENT_SCALE, pw // LATENT_SCALE)
    windows = [(x, y) for x in center_first(w, pw) for y in center_first(h, ph)]

    for i, (x, y) in enumerate(windows):
        box = [v // LATENT_SCALE for v in (x, y, x + pw, y + ph)]
        rgb, patch_latent = pipe(
            PROMPT, pano_latent=memory.to(dtype=torch.bfloat16), edit_image=images,
            coord_maps=maps[0], coord_maps_depth=maps[1], seed=seed,
            num_inference_steps=40, height=ph, width=pw, cfg_scale=1.0,
            crop_region_latent=box, weight_map_latent=latent_weights, gt_height=h, gt_width=w,
        )
        rx, ry = slice(x, x + pw), slice(y, y + ph)
        lx, ly = slice(box[0], box[2]), slice(box[1], box[3])
        weights[ry, rx] += rgb_mask
        latent_weights[ly, lx] += latent_mask
        pixels[:, :, ry, rx] += ((rgb + 1) / 2).float() * rgb_mask[None, None]
        latent[:, :, ly, lx] += patch_latent.float() * latent_mask[None, None]
        memory = latent / (latent_weights + 1e-6)
        if intermediate is not None or i == len(windows) - 1:
            pano = (pixels / (weights + 1e-6))[:, :, :out_h, :out_w]
            if intermediate is not None:
                save_image(pano, intermediate / f"patch-{i:03d}.png")
            if i == len(windows) - 1:
                save_image(pano, output)
