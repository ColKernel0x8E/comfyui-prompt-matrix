"""PromptMatrix node for ComfyUI."""

import torch
import comfy.sample
import comfy.samplers
from comfy.utils import ProgressBar

from .axes import (
    parse_axis, _substitute_prompt, RESERVED_KEYS, parse_reserved_values,
    _expand_seed_axis, check_seed_auto_mode,
    SEED_MIN, SEED_MAX, STEPS_MIN, STEPS_MAX, CFG_MIN, CFG_MAX, DENOISE_MIN, DENOISE_MAX,
)
from .grid import compose_grid


class PromptMatrix:
    """Run N×M prompt-variation grids through the full sampling pipeline."""

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "positive_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "rows": 6,
                    },
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "rows": 5,
                    },
                ),
                "x_axis": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "rows": 5,
                    },
                ),
                "y_axis": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "rows": 5,
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": SEED_MIN,
                        "max": SEED_MAX,
                        "control_after_generate": True,
                    },
                ),
                "batch_in_node": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "batch in node",
                        "label_off": "frontend control",
                    },
                ),
                "seed_count": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 256,
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 20,
                        "min": STEPS_MIN,
                        "max": STEPS_MAX,
                    },
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 7.0,
                        "min": CFG_MIN,
                        "max": CFG_MAX,
                        "step": 0.1,
                    },
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "width": (
                    "INT",
                    {
                        "default": 512,
                        "min": 64,
                        "max": 8192,
                        "step": 8,
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 512,
                        "min": 64,
                        "max": 8192,
                        "step": 8,
                    },
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": DENOISE_MIN,
                        "max": DENOISE_MAX,
                        "step": 0.01,
                    },
                ),
                "max_composite_width": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 512,
                        "max": 16384,
                    },
                ),
            },
            "optional": {
                "latent_image": ("LATENT",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("composite", "cells")
    FUNCTION = "execute"
    CATEGORY = "sampling/matrix"

    def execute(
        self,
        model,
        clip,
        vae,
        positive_prompt,
        negative_prompt,
        x_axis,
        y_axis,
        seed,
        batch_in_node,
        seed_count,
        steps,
        cfg,
        sampler_name,
        scheduler,
        width,
        height,
        denoise,
        max_composite_width,
        latent_image=None,
    ):
        # Parse axes; a single-entry result (key only, no values) is inactive —
        # except for <seed> alone, which auto-generates seed_count seeds.
        x_list = parse_axis(x_axis)
        y_list = parse_axis(y_axis)

        # Record whether <seed> alone was given before expansion — only that mode
        # requires batch_in_node=True (it reads seed_count to produce the values).
        x_seed_auto = x_list == ["<seed>"]
        y_seed_auto = y_list == ["<seed>"]

        x_list = _expand_seed_axis(x_list, seed, seed_count)
        y_list = _expand_seed_axis(y_list, seed, seed_count)

        if x_list is not None and len(x_list) == 1:
            x_list = None
        if y_list is not None and len(y_list) == 1:
            y_list = None

        x_active = x_list is not None
        y_active = y_list is not None

        # Active axes: key is first entry, values are the rest.
        # Inactive axes: empty key, single dummy value for the loop (never substituted).
        x_key    = x_list[0]  if x_active else ""
        y_key    = y_list[0]  if y_active else ""
        x_values = x_list[1:] if x_active else [""]
        y_values = y_list[1:] if y_active else [""]

        x_labels = x_values if x_active else None
        y_labels = y_values if y_active else None

        # Validate reserved keys
        if x_key in RESERVED_KEYS and x_key == y_key:
            raise ValueError(f"Both axes cannot use the same reserved key: {x_key}")
        check_seed_auto_mode(x_seed_auto, y_seed_auto, batch_in_node)

        x_typed = parse_reserved_values(x_key, x_values) if x_key in RESERVED_KEYS else None
        y_typed = parse_reserved_values(y_key, y_values) if y_key in RESERVED_KEYS else None

        n_x = len(x_values)
        n_y = len(y_values)
        total_cells = n_x * n_y

        latent_factor = vae.spacial_compression_encode()

        # Determine output size from latent_image if provided, otherwise use controls
        if latent_image is not None and "samples" in latent_image:
            latent_samples = latent_image["samples"]
            if hasattr(latent_samples, "shape") and latent_samples.ndim >= 4:
                effective_height = int(latent_samples.shape[-2] * latent_factor)
                effective_width = int(latent_samples.shape[-1] * latent_factor)
                latent_device = latent_samples.device
                latent_dtype = latent_samples.dtype
            else:
                effective_height = height
                effective_width = width
                latent_device = torch.device("cpu")
                latent_dtype = torch.float32
        else:
            effective_height = height
            effective_width = width
            latent_device = torch.device("cpu")
            latent_dtype = torch.float32

        # When frontend controls the seed, run a single matrix for this execution.
        # When batching in the node, run seed_count matrices with incrementing seeds.
        # A <seed> axis already encodes all seed variation, so suppress the outer loop.
        seed_axis_active = x_key == "<seed>" or y_key == "<seed>"
        effective_seed_count = 1 if seed_axis_active else (seed_count if batch_in_node else 1)

        # Initialize progress bar
        pbar = ProgressBar(effective_seed_count * total_cells)

        # Build latent once — sampler does not mutate the input tensor in place.
        if latent_image is None:
            latent_channels = getattr(vae, "latent_channels", 4)
            latent = {
                "samples": torch.zeros(
                    [1, latent_channels, effective_height // latent_factor, effective_width // latent_factor],
                    dtype=latent_dtype,
                    device=latent_device,
                )
            }
        else:
            latent = latent_image

        # Collect all cells per seed, then stack
        all_cells_per_seed = []
        all_composites = []

        for seed_idx in range(effective_seed_count):
            current_seed = seed + seed_idx

            cells_for_this_seed = []

            # Iterate over Y×X
            for yi, y_entry in enumerate(y_values):
                for xi, x_entry in enumerate(x_values):
                    # Resolve per-cell node parameters; reserved-key axes override node inputs.
                    cell_seed    = current_seed
                    cell_steps   = steps
                    cell_cfg     = cfg
                    cell_denoise = denoise

                    if x_key == "<seed>":      cell_seed    = x_typed[xi]
                    elif x_key == "<steps>":   cell_steps   = x_typed[xi]
                    elif x_key == "<cfg>":     cell_cfg     = x_typed[xi]
                    elif x_key == "<denoise>": cell_denoise = x_typed[xi]

                    if y_key == "<seed>":      cell_seed    = y_typed[yi]
                    elif y_key == "<steps>":   cell_steps   = y_typed[yi]
                    elif y_key == "<cfg>":     cell_cfg     = y_typed[yi]
                    elif y_key == "<denoise>": cell_denoise = y_typed[yi]

                    # Substitute in prompts; skip reserved keys (no text replacement).
                    current_pos_prompt = positive_prompt
                    current_neg_prompt = negative_prompt

                    for key, val in sorted(
                        [(x_key, x_entry), (y_key, y_entry)],
                        key=lambda kv: len(kv[0]),
                        reverse=True,
                    ):
                        if key in RESERVED_KEYS:
                            continue
                        current_pos_prompt = _substitute_prompt(current_pos_prompt, key, val)
                        current_neg_prompt = _substitute_prompt(current_neg_prompt, key, val)

                    # Encode prompts
                    pos_tokens = clip.tokenize(current_pos_prompt)
                    neg_tokens = clip.tokenize(current_neg_prompt)

                    pos_cond = clip.encode_from_tokens_scheduled(pos_tokens)
                    neg_cond = clip.encode_from_tokens_scheduled(neg_tokens)

                    # Prepare noise for sampling
                    noise = comfy.sample.prepare_noise(latent["samples"], cell_seed)

                    # Sample
                    samples = comfy.sample.sample(
                        model,
                        noise,
                        cell_steps,
                        cell_cfg,
                        sampler_name,
                        scheduler,
                        pos_cond,
                        neg_cond,
                        latent["samples"],
                        denoise=cell_denoise,
                        seed=cell_seed,
                    )

                    # Decode
                    image = vae.decode(samples)  # [B, H, W, 3] in [0, 1]

                    # Extract first image from batch
                    cell_image = image[0]  # [H, W, 3]

                    cells_for_this_seed.append(cell_image)

                    pbar.update(1)

            # Compose grid for this seed
            if len(cells_for_this_seed) > 0:
                composite = compose_grid(
                    cells_for_this_seed,
                    x_labels=x_labels,
                    y_labels=y_labels,
                    width=effective_width,
                    height=effective_height,
                    max_composite_width=max_composite_width,
                )
                all_composites.append(composite)
                all_cells_per_seed.extend(cells_for_this_seed)

        # Stack composites and cells
        if all_composites:
            composite_batch = torch.stack(all_composites, dim=0)  # [seed_count, H_grid, W_grid, 3]
        else:
            composite_batch = torch.zeros([1, 1, 1, 3], dtype=torch.float32)

        if all_cells_per_seed:
            cells_batch = torch.stack(all_cells_per_seed, dim=0)  # [total, H, W, 3]
        else:
            cells_batch = torch.zeros([1, 1, 1, 3], dtype=torch.float32)

        return (composite_batch, cells_batch)
