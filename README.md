# Furnishing

This is the **I2I home-furnishing generation** project that can be installed and run on the local PC envirnoment.

The project can be run on **NVIDIA FeForce RTX 3060Ti** with **8GB** of VRAM.

The total size of checkpoint file for the models requires around **30GB**.

---

## Environmental setup

To configure the environment and dependencies, you need to install uv

### Windows
```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
Or you can simply use `pip`.
```
pip install uv
```
After installation, run the following command,
```
uv sync
```
Then all the dependencies will be resolved.

---

## Generation
Simply run
```
python -m app.main --platform home --concept 1 batch_size 5
```
to generate furniture images.

- **platform** : Determine the aspect ratio of the image. It can be home(1:1), sns(3:4) or shortform(9:16).
- **concept** : Determine the environment concept and its text prompt. There are two choices(1 or 2).
- **batch_size** : Determine the amount of images generated at a time.

---

## Evaluation
You can evaluate the output via LLM evaluation score. Simply run
```
python -m app.evaluate
```
to get a csv file with each scores.

- **output_dir** : Set the directory that contains target output images
- **csv_path** : Set the directory that csv file will be written.
- **concurrency** : Set the amount of semaphore for the concurrency.
