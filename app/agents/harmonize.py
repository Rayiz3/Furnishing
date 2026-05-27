import gc

import cv2
from diffusers import AutoPipelineForImage2Image
from transformers import CLIPVisionModelWithProjection

from PIL import Image
import numpy as np
import torch
import yaml

from app.state import GraphState


with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)
    
    
class HarmonizerAgent:
    def __init__(self):
        pass
    
    
    def match_color_to_background(self, fg_rgba: Image, bg_rgb: Image):
        fg = np.array(fg_rgba.convert("RGBA")).astype(np.float32)
        bg = np.array(bg_rgb.convert("RGB")).astype(np.float32)

        alpha = fg[:, :, 3] > 0

        fg_rgb = fg[:, :, :3]
        bg_rgb = bg[:, :, :3]

        fg_mean = fg_rgb[alpha].mean(axis=0)
        fg_std = fg_rgb[alpha].std(axis=0) + 1e-6

        bg_mean = bg_rgb.mean(axis=(0, 1))
        bg_std = bg_rgb.std(axis=(0, 1)) + 1e-6

        matched = (fg_rgb - fg_mean) / fg_std * bg_std + bg_mean
        matched = np.clip(matched, 0, 255)

        out = fg.copy()
        out[:, :, :3][alpha] = matched[alpha]

        return Image.fromarray(out.astype(np.uint8), "RGBA")
    
    
    def alpha_composite(self, bg: Image, fg: Image):
        bg = bg.convert("RGBA")
        fg = fg.convert("RGBA")
        
        if bg.size != fg.size:
            bg = bg.resize(fg.size, Image.LANCZOS)
        
        bg.alpha_composite(fg)
        return bg.convert("RGB")
    
    
    def get_canny_image(self, img: Image):
        img = img.convert("RGB")
        arr = np.array(img)

        edges = cv2.Canny(arr, 80, 180)
        edges = np.stack([edges, edges, edges], axis=-1)

        return Image.fromarray(edges).convert("RGB")
    

    # node function
    def harmonize(self, state: GraphState):
        print("[Harmonizing]")
        
        torch.cuda.empty_cache()
        gc.collect()
        
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter",
            subfolder="sdxl_models/image_encoder",
            torch_dtype=torch.float16,
        )

        pipeline = AutoPipelineForImage2Image.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            image_encoder=image_encoder,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        
        pipeline.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )
        pipeline.set_ip_adapter_scale(0.2)
        pipeline.enable_sequential_cpu_offload()
        
        generator = torch.Generator(device="cuda").manual_seed(42)
        
        # memory optimization
        pipeline.enable_sequential_cpu_offload()
        
        prompts = config["prompts"]
        prompt = prompts["harmonize"]["pos"]
        neg_prompt = prompts["harmonize"]["neg"]
        
        adjusted_fg = self.match_color_to_background(state.segmented_img, state.background_img)
        harmonized_image = self.alpha_composite(state.background_img, adjusted_fg)
        
        refined_image = pipeline(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=harmonized_image.convert("RGB"),
            ip_adapter_image=state.background_img.convert("RGB"),
            strength=0.25,
            guidance_scale=5.0,
            num_inference_steps=25,
            #generator=generator,
        ).images[0]
        
        control_image = self.get_canny_image(refined_image)
        
        state.refined_img = refined_image
        state.control_img = control_image
        
        adjusted_fg.save(f"{state.intermediate_path}/{state.batch_index}_adjusted_image.png")
        harmonized_image.save(f"{state.intermediate_path}/{state.batch_index}_harmonized_image.png")
        refined_image.save(f"{state.intermediate_path}/{state.batch_index}_refined_image.png")
        print("[Harmonization Done]")
        
        # memory deallocation
        del pipeline
        del image_encoder
        torch.cuda.empty_cache()
        gc.collect()
        
        return state