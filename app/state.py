from PIL import Image
from typing import Any
from pydantic import BaseModel


class GraphState(BaseModel):
    timestamp: str = ""
    
    input_path: str = "inputs/input.jpg"
    intermediate_path: str = "logs"
    
    segmented_img: Any = Image.open("logs/segmented_image.png")
    cropped_img: Any = Image.open("logs/cropped_image.png")
    control_img: Any = Image.open("logs/control_image.png")
    background_img: Any = Image.open("logs/background_image.png")
    composed_img: Any = Image.open("logs/composed_image.png")
    refined_img: Any = Image.open("logs/refined_image.png")
    
    platform: str = "home"
    concept: int = 1
    
    batch_index: int = 0
    batch_size: int = 4
    