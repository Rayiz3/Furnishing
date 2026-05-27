import gc

from diffusers import AutoPipelineForInpainting, StableDiffusionXLControlNetImg2ImgPipeline, ControlNetModel

from PIL import Image
import numpy as np
import torch
import yaml

from app.state import GraphState


with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)
    
    
class DecoratorAgent:
    def __init__(self):
        pass
    
    
    def get_mask(self, img: Image, patch_size_ratio: float = 0.2, n: int = 6):
        alpha = np.array(img)[:, :, 3]
        
        rows = np.any(alpha > 0, axis=1)
        cols = np.any(alpha > 0, axis=0)
        
        # get bounding box
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        
        patch_size = int(min(y_max - y_min, x_max - x_min) * patch_size_ratio)
        rng = np.random.default_rng()
        
        mask_array = np.zeros_like(alpha, dtype=np.uint8)
        for _ in range(n):
            cx = rng.integers(x_min, x_max + 1)
            cy = rng.integers(y_min, y_max + 1)

            x1 = cx - patch_size // 2
            y1 = cy - patch_size // 2
            x2 = cx + patch_size // 2
            y2 = cy + patch_size // 2

            mask_array[y1:y2, x1:x2] = 255
            
        return Image.fromarray(mask_array)
    

    # node function
    def decorate(self, state: GraphState):
        print("[Adding objects]")
        
        torch.cuda.empty_cache()
        gc.collect()
        
        pipeline = AutoPipelineForInpainting.from_pretrained(
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            torch_dtype=torch.float16,
            variant="fp16").to("cuda")
        
        generator = torch.Generator(device="cuda").manual_seed(42)
        
        # memory optimization
        pipeline.enable_sequential_cpu_offload()
        
        prompts = config["prompts"][state.platform]
        prompt = f"{prompts["common"]}\n\n{prompts[state.concept]["obj"]}"
        neg_prompt = prompts["neg"]
        
        input_img = state.refined_img.convert("RGB")
        mask_img = self.get_mask(state.segmented_img.convert("RGBA"))
        
        output_image = pipeline(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=input_img,
            mask_image=mask_img,
            guidance_scale=9.9,
            width=state.segmented_img.width // 8 * 8,
            height=state.segmented_img.height // 8 * 8,
            num_inference_steps=30,  # steps between 15 and 30 work well for us
            strength=0.99,  # make sure to use `strength` below 1.0
            #generator=generator,
        ).images[0]
        
        
        mask_img.save(f"{state.intermediate_path}/{state.batch_index}_mask.png")
        
        output_name = f"{state.timestamp}_output_image_{state.platform}_{state.concept}_{state.batch_index}"
        output_image.save(f"{config["path"]["output"]}/{output_name}.png")
        print("[Object Added]")
        
        # memory deallocation
        del pipeline
        torch.cuda.empty_cache()
        gc.collect()
        
        return state
    
    
    # node function
    def make_shot(self, state: GraphState):
        state.batch_index += 1
        print(f"[Shot {state.batch_index}]")
        
        torch.cuda.empty_cache()
        gc.collect()

        controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0",
            torch_dtype=torch.float16,
            variant="fp16",
        )
        
        pipeline = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            controlnet=controlnet,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        
        # memory optimization
        pipeline.enable_sequential_cpu_offload()
        
        prompts = config["prompts"][state.platform]
        prompt = f"{prompts["common"]}\n\n{prompts[state.concept][f"frame{state.batch_index}"]}"
        neg_prompt = prompts["neg"]
        
        input_img = state.refined_img.convert("RGB")
        control_img = state.control_img.convert("RGB")
        
        frame_image = pipeline(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=input_img,
            control_image=control_img,
            strength=0.6,
            controlnet_conditioning_scale=0.6,
            guidance_scale=7.0,
            num_inference_steps=25,
        ).images[0]
        
        output_name = f"{state.timestamp}_output_image_{state.platform}_{state.concept}_{state.batch_index}"
        frame_image.save(f"{config["path"]["output"]}/{output_name}.png")
        print("[Shot Added]")
        
        # memory deallocation
        del pipeline
        torch.cuda.empty_cache()
        gc.collect()
        
        return state

    
    # conditional routing
    def loop_check(self, state: GraphState):
        if state.batch_index >= state.batch_size:
            return "end"
        elif state.platform == "shortform":
            return "next_shot"
        else:
            return "continue"