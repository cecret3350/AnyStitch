import torch
from PIL import Image
from tqdm import tqdm
from einops import rearrange
from typing import Union, List, Optional, Tuple

from ..core.device.npu_compatible_device import get_device_type
from ..diffusion import FlowMatchScheduler
from ..core import ModelConfig
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit

from transformers import AutoProcessor, AutoTokenizer
from ..models.flux2_text_encoder import Flux2TextEncoder
from ..models.flux2_dit import Flux2DiT
from ..models.flux2_vae import Flux2VAE
from ..models.z_image_text_encoder import ZImageTextEncoder


class Flux2ImagePipeline(BasePipeline):

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16,
        )
        self.scheduler = FlowMatchScheduler()
        self.text_encoder: Flux2TextEncoder = None
        self.text_encoder_qwen3: ZImageTextEncoder = None
        self.dit: Flux2DiT = None
        self.vae: Flux2VAE = None
        self.tokenizer: AutoProcessor = None
        self.in_iteration_models = ("dit",)
        self.units = [
            Flux2Unit_ShapeChecker(),
            Flux2Unit_PromptEmbedder(),
            Flux2Unit_Qwen3PromptEmbedder(),
            Flux2Unit_NoiseInitializer(),
            Flux2Unit_InputImageEmbedder(),
            Flux2Unit_EditImageEmbedder(),
            Flux2Unit_ImageIDs(),
            Flux2Unit_AR_Inference(),
        ]
        self.model_fn = model_fn_flux2
    
    
    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="tokenizer/"),
        vram_limit: float = None,
    ):
        # Initialize pipeline
        pipe = Flux2ImagePipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit)
        
        # Fetch models
        pipe.text_encoder = model_pool.fetch_model("flux2_text_encoder")
        pipe.text_encoder_qwen3 = model_pool.fetch_model("z_image_text_encoder")
        pipe.dit = model_pool.fetch_model("flux2_dit")
        pipe.vae = model_pool.fetch_model("flux2_vae")
        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            pipe.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config.path)
        
        # VRAM Management
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe
    
    
    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: str = "",
        cfg_scale: float = 1.0,
        embedded_guidance: float = 4.0,
        # Image
        input_image: Image.Image = None,
        denoising_strength: float = 1.0,
        # Edit
        edit_image: Union[Image.Image, List[Image.Image]] = None,
        edit_image_auto_resize: bool = True,
        # AR
        pano_latent: torch.Tensor = None,
        crop_region_latent: List[int] = None,
        weight_map_latent: torch.Tensor = None,
        gt_height=None,
        gt_width=None,
        # Shape
        height: int = 1024,
        width: int = 1024,
        # Randomness
        seed: int = None,
        rand_device: str = "cpu",
        # Steps
        num_inference_steps: int = 30,
        # Progress bar
        progress_bar_cmd = tqdm,
        coord_maps = None,
        coord_maps_depth = None,
    ):
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, dynamic_shift_len=height//16*width//16)

        # Parameters
        inputs_posi = {
            "prompt": prompt,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
        }
        inputs_shared = {
            "cfg_scale": cfg_scale, "embedded_guidance": embedded_guidance,
            "input_image": input_image, "denoising_strength": denoising_strength,
            "edit_image": edit_image, "edit_image_auto_resize": edit_image_auto_resize,
            "height": height, "width": width,
            "seed": seed, "rand_device": rand_device,
            "num_inference_steps": num_inference_steps,
            "coord_maps": coord_maps,
            "coord_maps_depth": coord_maps_depth,
            "pano_latent": pano_latent, "crop_region_latent": crop_region_latent, "weight_map_latent": weight_map_latent, "gt_height": gt_height, "gt_width": gt_width,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            noise_pred = self.cfg_guided_model_fn(
                self.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = self.step(self.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs_shared)
        
        # Decode
        self.load_models_to_device(['vae'])
        latents = rearrange(inputs_shared["latents"], "B (H W) C -> B C H W", H=inputs_shared["height"]//16, W=inputs_shared["width"]//16)
        image = self.vae.decode(latents)
        self.load_models_to_device([])

        return image, latents


class Flux2Unit_AR_Inference(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("image_ids", "edit_latents", "edit_image_ids", "gt_height", "gt_width", "pano_latent", "crop_region_latent", "weight_map_latent", "latents"),
            output_params=("latents", "input_latents", "image_ids", "edit_latents", "edit_image_ids"),
        )

    def process(self, pipe, image_ids, edit_latents, edit_image_ids, gt_height, gt_width, pano_latent, crop_region_latent, weight_map_latent, latents):
        H_latent = gt_height // 16
        W_latent = gt_width // 16

        
        w_start = crop_region_latent[0]
        h_start = crop_region_latent[1]
        w_end = crop_region_latent[2]
        h_end = crop_region_latent[3]

        # ==========================================
        # Step A: 对目标画布 (Noisy GT & IDs) 进行 Crop
        # ==========================================
        B, C, _, _ = pano_latent.shape

        weight_map_latent_cropped = weight_map_latent[h_start:h_end, w_start:w_end].reshape((h_end - h_start) * (w_end - w_start))

        latents_2d = pano_latent
        latents_cropped = latents_2d[:, :, h_start:h_end, w_start:w_end].permute(0, 2, 3, 1).reshape(B, (h_end - h_start) * (w_end - w_start), C)

        noisy_latents_cropped = latents.view(B, H_latent, W_latent, C)[:, h_start:h_end, w_start:w_end, :].reshape(B, (h_end - h_start) * (w_end - w_start), C)

        ids_2d = image_ids.view(1, H_latent, W_latent, 2, 4)
        ids_cropped = ids_2d[:, h_start:h_end, w_start:w_end, :, :].reshape(1, (h_end - h_start) * (w_end - w_start), 2, 4)

        mask = weight_map_latent_cropped > 0
        latents_cropped_selected = latents_cropped[:, mask, :]
        ids_cropped_selected = ids_cropped[:, mask, :, :]

        # ==========================================
        # Step B: 对条件图像 (Edit Latents) 进行 Bounding Box 过滤
        # ==========================================
        h_warped = edit_image_ids[0, :, 0, 1] 
        w_warped = edit_image_ids[0, :, 0, 2]

        larger_h_start = h_start
        larger_w_start = w_start
        larger_h_end = larger_h_start + 64
        larger_w_end = larger_w_start + 64

        larger_h_start = max(0, larger_h_start)
        larger_w_start = max(0, larger_w_start)
        larger_h_end = min(H_latent, larger_h_end)
        larger_w_end = min(W_latent, larger_w_end)

        mask = (h_warped >= larger_h_start) & (h_warped < larger_h_end) & \
               (w_warped >= larger_w_start) & (w_warped < larger_w_end)

        edit_latents_filtered = edit_latents[:, mask, :]
        edit_image_ids_filtered = edit_image_ids[:, mask, :, :]

        frame_ids = edit_image_ids_filtered[:, :, :, 0]
        frame_id_classes_before = torch.sort(torch.unique(torch.round(frame_ids).to(torch.long)))[0]


        frame_ids_int = torch.round(frame_ids).to(torch.long)
        frame_ids_reencoded = torch.empty_like(frame_ids_int)
        for new_frame_id, old_frame_id in enumerate(frame_id_classes_before):
            frame_ids_reencoded[frame_ids_int == old_frame_id] = new_frame_id * 10
        edit_image_ids_filtered[:, :, :, 0] = frame_ids_reencoded.to(edit_image_ids_filtered.dtype)
        edit_image_ids_filtered[:, :, :, 0] = edit_image_ids_filtered[:, :, :, 0] + 10.


        edit_latents_filtered = torch.cat([edit_latents_filtered, latents_cropped_selected], dim=1)
        edit_image_ids_filtered = torch.cat([edit_image_ids_filtered, ids_cropped_selected], dim=1)

        edit_image_ids_filtered[:, :, :, 0] = edit_image_ids_filtered[:, :, :, 0] + 10.

        if edit_image_ids_filtered.shape[1] > 0:
            norm_h_start = edit_image_ids_filtered[0, :, :, 1].min()
            norm_w_start = edit_image_ids_filtered[0, :, :, 2].min()
            edit_image_ids_filtered[0, :, :, 1] -= norm_h_start
            edit_image_ids_filtered[0, :, :, 2] -= norm_w_start
            ids_cropped[0, :, :, 1] -= norm_h_start
            ids_cropped[0, :, :, 2] -= norm_w_start








        return {
            "latents": noisy_latents_cropped,
            "input_latents": latents_cropped,
            "image_ids": ids_cropped,
            "edit_latents": edit_latents_filtered,
            "edit_image_ids": edit_image_ids_filtered,
        }


class Flux2Unit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width"),
            output_params=("height", "width"),
        )

    def process(self, pipe: Flux2ImagePipeline, height, width):
        height, width = pipe.check_resize_height_width(height, width)
        return {"height": height, "width": width}


class Flux2Unit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            output_params=("prompt_emb", "prompt_emb_mask"),
            onload_model_names=("text_encoder",)
        )
        self.system_message = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation."

    def format_text_input(self, prompts: List[str], system_message: str = None):
        # Remove [IMG] tokens from prompts to avoid Pixtral validation issues
        # when truncation is enabled. The processor counts [IMG] tokens and fails
        cleaned_txt = [prompt.replace("[IMG]", "") for prompt in prompts]

        return [
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_message}],
                },
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]
            for prompt in cleaned_txt
        ]

    def get_mistral_3_small_prompt_embeds(
        self,
        text_encoder,
        tokenizer,
        prompt: Union[str, List[str]],
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        max_sequence_length: int = 512,
        # fmt: off
        system_message: str = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object attribution and actions without speculation.",
        # fmt: on
        hidden_states_layers: List[int] = (10, 20, 30),
    ):
        dtype = text_encoder.dtype if dtype is None else dtype
        device = text_encoder.device if device is None else device

        prompt = [prompt] if isinstance(prompt, str) else prompt

        # Format input messages
        messages_batch = self.format_text_input(prompts=prompt, system_message=system_message)

        # Process all messages at once
        inputs = tokenizer.apply_chat_template(
            messages_batch,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_sequence_length,
        )

        # Move to device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        # Forward pass through the model
        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        # Only use outputs from intermediate layers and stack them
        out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
        out = out.to(dtype=dtype, device=device)

        batch_size, num_channels, seq_len, hidden_dim = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

        return prompt_embeds
    
    def prepare_text_ids(
        self,
        x: torch.Tensor,  # (B, L, D) or (L, D)
        t_coord: Optional[torch.Tensor] = None,
    ):
        B, L, _ = x.shape
        out_ids = []

        for i in range(B):
            t = torch.arange(1) if t_coord is None else t_coord[i]
            h = torch.arange(1)
            w = torch.arange(1)
            l = torch.arange(L)

            coords = torch.cartesian_prod(t, h, w, l)
            out_ids.append(coords)

        return torch.stack(out_ids)

    def encode_prompt(
        self,
        text_encoder,
        tokenizer,
        prompt: Union[str, List[str]],
        dtype = None,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 512,
        text_encoder_out_layers: Tuple[int] = (10, 20, 30),
    ):
        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_embeds = self.get_mistral_3_small_prompt_embeds(
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                prompt=prompt,
                dtype=dtype,
                device=device,
                max_sequence_length=max_sequence_length,
                system_message=self.system_message,
                hidden_states_layers=text_encoder_out_layers,
            )

        batch_size, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        text_ids = self.prepare_text_ids(prompt_embeds)
        text_ids = text_ids.to(device)
        return prompt_embeds, text_ids

    def process(self, pipe: Flux2ImagePipeline, prompt):
        if pipe.text_encoder_qwen3 is not None:
            return {}
        
        pipe.load_models_to_device(self.onload_model_names)
        prompt_embeds, text_ids = self.encode_prompt(
            pipe.text_encoder, pipe.tokenizer, prompt,
            dtype=pipe.torch_dtype, device=pipe.device,
        )
        return {"prompt_embeds": prompt_embeds, "text_ids": text_ids}


class Flux2Unit_Qwen3PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            output_params=("prompt_emb", "prompt_emb_mask"),
            onload_model_names=("text_encoder_qwen3",)
        )
        self.hidden_states_layers = (9, 18, 27)  # Qwen3 layers

    def get_qwen3_prompt_embeds(
        self,
        text_encoder: ZImageTextEncoder,
        tokenizer: AutoTokenizer,
        prompt: Union[str, List[str]],
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        max_sequence_length: int = 512,
    ):
        dtype = text_encoder.dtype if dtype is None else dtype
        device = text_encoder.device if device is None else device

        prompt = [prompt] if isinstance(prompt, str) else prompt

        all_input_ids = []
        all_attention_masks = []

        for single_prompt in prompt:
            messages = [{"role": "user", "content": single_prompt}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_sequence_length,
            )

            all_input_ids.append(inputs["input_ids"])
            all_attention_masks.append(inputs["attention_mask"])

        input_ids = torch.cat(all_input_ids, dim=0).to(device)
        attention_mask = torch.cat(all_attention_masks, dim=0).to(device)

        # Forward pass through the model
        with torch.inference_mode():
            output = text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

        # Only use outputs from intermediate layers and stack them
        out = torch.stack([output.hidden_states[k] for k in self.hidden_states_layers], dim=1)
        out = out.to(dtype=dtype, device=device)

        batch_size, num_channels, seq_len, hidden_dim = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)
        return prompt_embeds

    def prepare_text_ids(
        self,
        x: torch.Tensor,  # (B, L, D) or (L, D)
        t_coord: Optional[torch.Tensor] = None,
    ):
        B, L, _ = x.shape
        out_ids = []

        for i in range(B):
            # 1. 确定序列索引
            l_idx = torch.arange(L, device=x.device)
            
            # 2. 文本没有 2D 空间和投影属性，填充 0
            zeros = torch.zeros(L, device=x.device)
            
            # 3. 堆叠成 4 维坐标 (严格对齐图像的 [t, h, w, c] 格式)
            # 文本没有时空维度，所以前三维给 0，序列索引放在最后一维
            coords = torch.stack([
                zeros,  # Dim 0: 对应图像的 t (Time/View)
                zeros,  # Dim 1: 对应图像的 h (Height)
                zeros,  # Dim 2: 对应图像的 w (Width)
                l_idx   # Dim 3: 对应图像的 c (Channel/Sequence)
            ], dim=1)
            
            out_ids.append(coords)

        return torch.stack(out_ids) # 返回 (B, L, 4)

    def encode_prompt(
        self,
        text_encoder: ZImageTextEncoder,
        tokenizer: AutoTokenizer,
        prompt: Union[str, List[str]],
        dtype = None,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 512,
    ):
        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_embeds = self.get_qwen3_prompt_embeds(
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                prompt=prompt,
                dtype=dtype,
                device=device,
                max_sequence_length=max_sequence_length,
            )

        batch_size, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        text_ids = self.prepare_text_ids(prompt_embeds)
        text_ids = text_ids.to(device)
        return prompt_embeds, text_ids

    def process(self, pipe: Flux2ImagePipeline, prompt):
        if pipe.text_encoder_qwen3 is None:
            return {}
        
        pipe.load_models_to_device(self.onload_model_names)
        prompt_embeds, text_ids = self.encode_prompt(
            pipe.text_encoder_qwen3, pipe.tokenizer, prompt,
            dtype=pipe.torch_dtype, device=pipe.device,
        )
        return {"prompt_embeds": prompt_embeds, "text_ids": text_ids}


class Flux2Unit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("gt_height", "gt_width", "seed", "rand_device"),
            output_params=("noise",),
        )

    def process(self, pipe: Flux2ImagePipeline, gt_height, gt_width, seed, rand_device):
        noise = pipe.generate_noise((1, 128, gt_height//16, gt_width//16), seed=seed, rand_device=rand_device, rand_torch_dtype=pipe.torch_dtype)
        noise = noise.reshape(1, 128, gt_height//16 * gt_width//16).permute(0, 2, 1)
        return {"noise": noise}


class Flux2Unit_InputImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "noise"),
            output_params=("latents", "input_latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: Flux2ImagePipeline, input_image, noise):
        if input_image is None:
            return {"latents": noise, "input_latents": None}
        pipe.load_models_to_device(['vae'])
        image = pipe.preprocess_image(input_image)
        input_latents = pipe.vae.encode(image)
        input_latents = rearrange(input_latents, "B C H W -> B (H W) C")
        latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
        return {"latents": latents, "input_latents": input_latents}


class Flux2Unit_EditImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("edit_image", "edit_image_auto_resize", "coord_maps", "coord_maps_depth"),
            output_params=("edit_latents", "edit_image_ids"),
            onload_model_names=("vae",)
        )

    def process_image_ids_warp(self, image_latents, coord_maps, coord_maps_depth, scale=10):
        t_coords = [scale + scale * t for t in torch.arange(0, len(image_latents))]
        t_coords = [t.view(-1) for t in t_coords]

        image_latent_ids = []
        
        for x, t, map_np, map_d_np in zip(image_latents, t_coords, coord_maps, coord_maps_depth):
            x = x.squeeze(0) # [C, H, W]
            _, h_latent, w_latent = x.shape
            
            map_tensor = torch.from_numpy(map_np).float().to(x.device) 
            map_depth_tensor = torch.from_numpy(map_d_np).float().to(x.device) 
            
            u_coords = map_tensor[..., 0].flatten() 
            v_coords = map_tensor[..., 1].flatten() 
            u_depth_coords = map_depth_tensor[..., 0].flatten() 
            v_depth_coords = map_depth_tensor[..., 1].flatten() 
            
            num_tokens = h_latent * w_latent
            
            t_col = t.repeat(num_tokens).to(x.device)
            c_col = torch.zeros(num_tokens, device=x.device)

            # 分别构造 true depth 和 avg depth 的 4 维 ID [t, h, w, c]
            ids_avg = torch.stack([t_col, v_coords, u_coords, c_col], dim=1)
            ids_true = torch.stack([t_col, v_depth_coords, u_depth_coords, c_col], dim=1)
            
            # 增加一个组别维度 dim=1，形状变为 (Num_tokens, 2, 4)
            x_ids = torch.stack([ids_true, ids_avg], dim=1)
            
            image_latent_ids.append(x_ids)

        image_latent_ids = torch.cat(image_latent_ids, dim=0)
        image_latent_ids = image_latent_ids.unsqueeze(0) # (1, Total_Tokens, 2, 4)

        return image_latent_ids
    
    def process(self, pipe: Flux2ImagePipeline, edit_image, edit_image_auto_resize, coord_maps, coord_maps_depth):
        if edit_image is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        if isinstance(edit_image, Image.Image):
            edit_image = [edit_image]
        edit_latents = []
        for image in edit_image:
            # Preprocess
            # Encode
            image = pipe.preprocess_image(image)
            latents = pipe.vae.encode(image)
            edit_latents.append(latents)
            edit_image_ids = self.process_image_ids_warp(edit_latents, coord_maps, coord_maps_depth).to(pipe.device)
        edit_latents = torch.concat([rearrange(latents, "B C H W -> B (H W) C") for latents in edit_latents], dim=1)
        return {"edit_latents": edit_latents, "edit_image_ids": edit_image_ids}


class Flux2Unit_ImageIDs(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("gt_height", "gt_width"),
            output_params=("image_ids",),
        )

    def prepare_latent_ids(self, h_latent, w_latent):
        # 1. 生成基础的 H 和 W 序列
        h_range = torch.arange(h_latent)
        w_range = torch.arange(w_latent)

        # 2. 生成标准的 2D 网格坐标 [H*W, 2]
        grid = torch.cartesian_prod(h_range, w_range) 
        h_coords = grid[:, 0]
        w_coords = grid[:, 1]
        num_tokens = h_coords.shape[0]

        # 3. 构造 4 维坐标列: [t, h, w, c]
        # Dim 0: View ID / Time (GT 画布统一设为 0)
        t_col = torch.zeros(num_tokens)
        
        # Dim 3: Layer/Reserved (统一设为 0)
        c_col = torch.zeros(num_tokens)

        # 4. 核心逻辑：对于目标画布，True和Avg的坐标是完全等价的
        ids_true = torch.stack([t_col, h_coords, w_coords, c_col], dim=1)
        ids_avg = torch.stack([t_col, h_coords, w_coords, c_col], dim=1)

        # 5. 使用 stack 组合成 [H*W, 2, 4]，与 edit_image_ids 形状完美对齐
        latent_ids = torch.stack([ids_true, ids_avg], dim=1)

        # 6. 扩充 batch 维度并返回 [1, H*W, 2, 4]
        return latent_ids.unsqueeze(0)

    def process(self, pipe: Flux2ImagePipeline, gt_height, gt_width):
        # 注意：确认你的 VAE 缩放比例，如果是 16 则用 // 16
        image_ids = self.prepare_latent_ids(gt_height // 16, gt_width // 16).to(pipe.device)
        return {"image_ids": image_ids}


def model_fn_flux2(
    dit: Flux2DiT,
    latents=None,
    timestep=None,
    embedded_guidance=None,
    prompt_embeds=None,
    text_ids=None,
    image_ids=None,
    edit_latents=None,
    edit_image_ids=None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    **kwargs,
):
    image_seq_len = latents.shape[1]
    if edit_latents is not None:
        image_seq_len = latents.shape[1]
        latents = torch.concat([latents, edit_latents], dim=1)
        image_ids = torch.concat([image_ids, edit_image_ids], dim=1)
    embedded_guidance = torch.tensor([embedded_guidance], device=latents.device)
    model_output = dit(
        hidden_states=latents,
        timestep=timestep / 1000,
        guidance=embedded_guidance,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
    )
    model_output = model_output[:, :image_seq_len]
    return model_output
