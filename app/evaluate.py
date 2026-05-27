import argparse
import os
import re
import asyncio
import base64
import csv
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from pydantic.v1 import BaseModel, Field
import yaml


load_dotenv()

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY")

with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)


class ImageEvalOutput(BaseModel):
    product_preservation : int = Field(ge=0, le=10)
    concept_fitness      : int = Field(ge=0, le=10)
    platform_fitness      : int = Field(ge=0, le=10)
    usability            : int = Field(ge=0, le=10)


def encode_image_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
    

def get_eval_prompt(platform: str, concept: int):
    prompts = config["prompts"]
    
    return f"""
You are an evaluator for furniture/product promotional images.

Given the input image, evaluate the following four categories on a scale from 0 to 10.

1. product_preservation
- How well the original product's structure, color, and patterns are preserved
- How accurately the product identity is maintained

2. concept_fitness
- Whether the background and composition match the intended concept
- How faithfully the concept prompt is reflected in the image
- Prompt: {prompts[platform][concept]["pos"]}

3. platform_fitness
- Whether the image is appropriate for the target promotional platform such as Instagram, interior-commerce platforms, or short-form content
- How faithfully the platform-related prompt is reflected
- Prompt: {prompts["background"]} {prompts[platform]["common"]}

4.  
- Whether the image is polished enough for actual commercial usage
- Overall visual attractiveness and quality

Return ONLY the scores for each category using structured output.
"""
    

async def evaluate_single_image(
    image_path: Path,
    chain,
    semaphore: asyncio.Semaphore,
    platform: str = "home",
    concept: int = 1,
) -> dict:
    async with semaphore:
        image_b64 = encode_image_base64(image_path)

        result: ImageEvalOutput = await chain.ainvoke([
            HumanMessage(
                content=[
                    {"type": "text", "text": get_eval_prompt(platform, concept)},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        },
                    },
                ]
            )
        ])
        total_score = (result.product_preservation + result.concept_fitness + result.platform_fitness + result.usability) * 5/4

        return {
            "filename": image_path.name,
            "platform": platform,
            "concept": concept,
            "product_preservation": result.product_preservation,
            "concept_fitness": result.concept_fitness,
            "platform_fitness": result.platform_fitness,
            "usability": result.usability,
            "total": total_score,
        }
        

async def main(
    output_dir: str = "outputs",
    csv_path: str = "outputs/evaluation.csv",
    max_concurrency: int = 4,
) -> List[dict]:
    output_path = Path(output_dir)
    image_paths = sorted(output_path.glob("*.png"))
    pattern = re.compile(r".*_output_image_(?P<platform>home|sns)_(?P<concept>[12])_\d+\.png$")
    
    llm = ChatOpenAI(
        model="gpt-5-mini",
        max_tokens=2048,
        api_key=OPENAI_API_KEY,
    )
    
    chain = llm.with_structured_output(
        ImageEvalOutput,
        method="function_calling",
    )
    
    semaphore = asyncio.Semaphore(max_concurrency)
    
    tasks = []
    
    for image_path in image_paths:
        match = pattern.match(image_path.name)

        if not match:
            print(f"skip: {image_path.name}")
            continue

        platform = match.group("platform")
        concept = int(match.group("concept"))
        
        tasks.append(evaluate_single_image(
            image_path=image_path,
            chain=chain,
            semaphore=semaphore,
            platform=platform,
            concept=concept,
        ))

    rows = await asyncio.gather(*tasks)

    csv_output_path = Path(csv_path)
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "platform",
                "concept",
                "product_preservation",
                "concept_fitness",
                "platform_fitness",
                "usability",
                "total",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, default="outputs",)
    parser.add_argument("--csv_path", type=str, default="outputs/evaluation.csv",)
    parser.add_argument("--concurrency", type=int, default=4,)
    
    args = parser.parse_args()
    
    asyncio.run(
        main(
            output_dir=args.output_dir,
            csv_path=args.csv_path,
            max_concurrency=args.concurrency,
        )
    )