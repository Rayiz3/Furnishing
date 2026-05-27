import argparse
from datetime import datetime
import os

import yaml

from app.state import GraphState
from app.workflow import create_workflow

with open('config.yaml', 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)

def main(
    platform: str = "home",
    concept: int = 1,
    batch_size: int = 4
):
    app = create_workflow()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(f"{config['path']['intermediate']}/{timestamp}", exist_ok=True)
    
    print("[Invoking workflow]")
    initial_state = GraphState(
        timestamp=timestamp,
        intermediate_path=f"{config['path']['intermediate']}/{timestamp}",
        platform=platform,
        concept=concept,
        batch_size=batch_size,
    )
    final_state = app.invoke(initial_state)

    print("[Done]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--platform", type=str, default="home",)
    parser.add_argument("--concept", type=int, default=1,)
    parser.add_argument("--batch_size", type=int, default=4,)

    args = parser.parse_args()
     
    main(
        platform=args.platform,
        concept=args.concept,
        batch_size=args.batch_size
    )
