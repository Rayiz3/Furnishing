import os

from diffusers import StableDiffusionXLImg2ImgPipeline, ControlNetModel, AutoencoderKL, DiffusionPipeline, EulerAncestralDiscreteScheduler
from diffusers.utils import load_image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
from PIL import Image
import numpy as np
import yaml
import torch
import cv2

from app.state import GraphState


with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)

    
class ViewAlignmentAgent:
    def __init__(self):
        self.output_path = config["path"]["intermediate"]

        vae = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix",
            torch_dtype=torch.float16,
        )
        
        self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter",
            subfolder="sdxl_models/image_encoder",
            torch_dtype=torch.float16,
        )
        
        self.clip_image_processor = CLIPImageProcessor()

        self.pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            vae=vae,
            image_encoder=self.image_encoder,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )

        self.pipeline.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )

        self.pipeline.set_ip_adapter_scale(0.35)

        # memory optimization
        # self.pipeline.enable_attention_slicing()
        # self.pipeline.enable_sequential_cpu_offload()
        
        self.multiview_pipeline = DiffusionPipeline.from_pretrained(
            "sudo-ai/zero123plus-v1.1",
            custom_pipeline="sudo-ai/zero123plus-pipeline",
            torch_dtype=torch.float16,
        )
        
        self.multiview_pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
            self.multiview_pipeline.scheduler.config,
            timestep_spacing="trailing",
        )
        
    
    def get_multiview(self, image: Image):
        self.multiview_pipeline.to("cuda")
        
        result = self.multiview_pipeline(
            image,
            num_inference_steps=55,
        ).images[0]
        
        os.makedirs(self.output_path, exist_ok=True)
        result.save(f"{self.output_path}/multiview_image.png")
        
        return result


    def split_grid(self, image: Image):
        multiview_images = self.get_multiview(image)
        
        w, h = multiview_images.size
        cell_w = w // 2
        cell_h = h // 3

        views = []
        for row in range(3):
            for col in range(2):
                views.append(
                    multiview_images.crop((
                        col * cell_w,
                        row * cell_h,
                        (col + 1) * cell_w,
                        (row + 1) * cell_h,
                    ))
                )
                
        for i, view in enumerate(views):
            view.save(f"{self.output_path}/multi_view_{i}.png")

        return views
        
        
    # node function
    def align_view(self, state: GraphState):
        input_img = load_image(f"{self.output_path}/cropped_image.png").convert("RGB")
        multiview_imgs = self.split_grid(input_img)
        image = multiview_imgs[5].convert("RGB")
        
        # gpu deallocation
        self.multiview_pipeline.to("cpu")
        del self.multiview_pipeline
        torch.cuda.empty_cache()
        
        # gpu allocation
        self.pipeline.enable_vae_slicing()
        self.pipeline.to("cuda")
        
        prompt = (
            "front view, 0 degrees, of the same furniture product, "
            "perfectly centered and symmetrical, no perspective, "
            "preserve exact design, proportions, dimensions, "
            "same materials, same colors, same details, "
            "product photography, studio lighting, white background"
        )

        negative_prompt = (
            "angled view, side view, perspective, distortion, cropped, "
            "deformed, stretched, extra parts, missing parts, different design, "
            "color change, multiple objects, background clutter, text, watermark, blurry"
        )
        
        aligned_img = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            ip_adapter_image=[input_img],
            strength=0.3,
            guidance_scale=8.0,
            num_inference_steps=75,
        ).images[0]
        
        # gpu deallocation
        self.pipeline.to("cpu")
        torch.cuda.empty_cache()
                
        os.makedirs(self.output_path, exist_ok=True)
        aligned_img.save(f"{self.output_path}/aligned_image.png")
        
        return state