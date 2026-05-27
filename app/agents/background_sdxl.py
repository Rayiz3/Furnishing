import cv2
from diffusers import AutoPipelineForInpainting
from diffusers.utils import load_image
from transformers import CLIPVisionModelWithProjection

from PIL import Image
import numpy as np
import torch
import yaml

from app.state import GraphState


with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)
    
    
class BackgroundGeneratorAgent:
    def __init__(self):
        self.output_path = config["path"]["intermediate"]
        self.reference_path = config["path"]["reference"]
    
    
    def get_mask(self, img: Image):
        alpha = np.array(img)[:, :, 3]
        mask = Image.fromarray((alpha == 0).astype(np.uint8) * 255)
        
        mask.save(f"{self.output_path}/mask.png")
        
        return mask
    
    
    def white_bg(self, img: Image):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        
        return bg.convert("RGB")
    

    # node function
    def inpaint(self, state: GraphState):

        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter",
            subfolder="sdxl_models/image_encoder",
            torch_dtype=torch.float16,
        )
        
        pipeline = AutoPipelineForInpainting.from_pretrained(
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            image_encoder=image_encoder,
            torch_dtype=torch.float16,
            variant="fp16").to("cuda")
        
        pipeline.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )
        pipeline.set_ip_adapter_scale(0.5)
        
        generator = torch.Generator(device="cuda").manual_seed(42)
        
        # memory optimization
        pipeline.enable_sequential_cpu_offload()
        
        prompts = config["prompts"][state.platform]
        prompt = f"{prompts["common"]}\n\n{prompts[state.concept]["pos"]}"
        neg_prompt = prompts["neg"]
        
        input_img = state.cropped_img.convert("RGB")
        mask_img = self.get_mask(state.segmented_img.convert("RGBA"))
        reference_img1 = load_image(f"{self.reference_path}/{state.platform}_{state.concept}_1.png").convert("RGB")
        reference_img2 = load_image(f"{self.reference_path}/{state.platform}_{state.concept}_2.png").convert("RGB")
        
        output_image = pipeline(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=input_img,
            mask_image=mask_img,
            ip_adapter_image=[[reference_img1, reference_img2]],
            guidance_scale=9.0,
            num_inference_steps=20,  # steps between 15 and 30 work well for us
            strength=0.99,  # make sure to use `strength` below 1.0
            #generator=generator,
        ).images[0]
        
        output_image.save(f"{self.output_path}/{state.batch_index}_inpainted_image.png")
        
        return state