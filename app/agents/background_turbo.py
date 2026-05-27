import gc

import cv2
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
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
        self.reference_path = config["path"]["reference"]
        
        
    def get_canny_image(self, img: Image):
        img = img.convert("RGB")
        arr = np.array(img)

        edges = cv2.Canny(arr, 80, 180)
        edges = np.stack([edges, edges, edges], axis=-1)

        return Image.fromarray(edges).convert("RGB")
    
    
    def gray_bg(self, img: Image):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (128, 128, 128, 255))
        bg.alpha_composite(img)
        
        return bg.convert("RGB")
    
    
    def alpha_composite(self, bg: Image, fg: Image):
        bg = bg.convert("RGBA")
        fg = fg.convert("RGBA")

        if bg.size != fg.size:
            fg = fg.resize(bg.size, Image.LANCZOS)

        bg.alpha_composite(fg)
        return bg.convert("RGB")
    

    # node function
    def generate_background(self, state: GraphState):
        state.batch_index += 1
        print(f"== batch index: {state.batch_index} ==")
        print("[Generating Background]")
        
        torch.cuda.empty_cache()
        gc.collect()

        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            "h94/IP-Adapter",
            subfolder="sdxl_models/image_encoder",
            torch_dtype=torch.float16,
        )
        
        controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0",
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
                
        pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
            "stabilityai/sdxl-turbo",
            controlnet=controlnet,
            image_encoder=image_encoder,
            torch_dtype=torch.float16,
            variant="fp16",
        )

        pipeline.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )
        pipeline.set_ip_adapter_scale(0.25)
        pipeline.enable_sequential_cpu_offload()
        
        prompts = config["prompts"]
        prompt = (
            f"{prompts["background"]} "
            f"{prompts[state.platform]['common']} "
            f"{prompts[state.platform][state.concept]['pos']}"
        )
        neg_prompt = prompts[state.platform]["neg"]
        
        segmented_img = state.segmented_img.convert("RGBA")
        control_img = self.get_canny_image(self.gray_bg(segmented_img))
        reference_img1 = load_image(f"{self.reference_path}/{state.platform}_{state.concept}_1.png").convert("RGB")
        reference_img2 = load_image(f"{self.reference_path}/{state.platform}_{state.concept}_2.png").convert("RGB")
        
        background_img = pipeline(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=control_img,
            controlnet_conditioning_scale=0.65,
            ip_adapter_image=[[reference_img1, reference_img2]],
            width=segmented_img.width,
            height=segmented_img.height,
            num_inference_steps=4,
            guidance_scale=0.0,
            #generator=generator,
        ).images[0]
        
        # composite the generated background with the segmented foreground
        composed_img = self.alpha_composite(background_img, segmented_img)
        state.background_img = background_img
        state.composed_img = composed_img
        state.control_img = control_img
        
        composed_img.save(f"{state.intermediate_path}/{state.batch_index}_composed_image.png")
        control_img.save(f"{state.intermediate_path}/control_image.png")
        background_img.save(f"{state.intermediate_path}/{state.batch_index}_background.png")
        print("[Background Generated]")
        
        # memory deallocation
        del pipeline
        del controlnet
        del image_encoder
        torch.cuda.empty_cache()
        gc.collect()
        
        return state