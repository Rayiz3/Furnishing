import os

from rembg import remove
from PIL import Image, ImageOps
import numpy as np
import yaml

from app.state import GraphState


with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)


# Preprocessor : crop the background, fit the aspect ration, and align the image #
class PreprocessorAgent:
    def __init__(self):
        pass
    
    
    def get_center(self, img: Image):
        alpha = np.array(img)[:, :, 3]
        rows = np.any(alpha > 0, axis=1)
        cols = np.any(alpha > 0, axis=0)
        
        # get bounding box
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        
        y_mid = (y_min + y_max) // 2
        x_mid = (x_min + x_max) // 2
        
        return y_mid, x_mid
    
    
    def set_padding(self, img: Image, x_mid:int, y_mid: int, size: int = 768, platform: str = "home"):
        img = img.convert("RGBA")
        wid, hei = img.size
        
        square_size = min(x_mid, wid - x_mid, y_mid, hei - y_mid)
        cropped_img = img.crop((x_mid - square_size, y_mid - square_size, x_mid + square_size, y_mid + square_size))
        
        if platform == "sns":
            target_height = int(size * (4 / 3))
        elif platform == "shortform":
            target_height = int(size * (16 / 9))
        else:
            target_height = size
        target_width = size
            
        resized_cropped = cropped_img.resize((target_width, target_width), resample=Image.BICUBIC)
        
        padded_img = Image.new("RGBA", (target_width, target_height), (0, 0, 0, 0))
        
        paste_x = 0
        if platform == "shortform":
            paste_y = target_height // 3
        else:
            paste_y = (target_height - size) // 2
        
        padded_img.paste(resized_cropped, (paste_x, paste_y), mask=resized_cropped)

        return padded_img
    
    
    # node function
    def preprocess(self, state: GraphState):
        print("[Preprocessing]")
        input_img = Image.open(state.input_path)
        input_img = ImageOps.exif_transpose(input_img).convert("RGB")
        
        segmented_img = remove(input_img)
        
        y_mid, x_mid = self.get_center(segmented_img)
        segmented_img = self.set_padding(segmented_img, x_mid=x_mid, y_mid=y_mid, platform=state.platform)
        
        state.segmented_img = segmented_img
        
        segmented_img.save(f"{state.intermediate_path}/segmented_image.png")
        print("[Preprocessing Done]")

        return state
        

if __name__ == "__main__":
    state = GraphState()
    agent = PreprocessorAgent()
    
    agent.preprocess(state)
    