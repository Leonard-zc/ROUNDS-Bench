import runpy
from pathlib import Path


if __name__ == "__main__":
    script = Path(__file__).with_name("6-DeepSeek-R1-Distill-Qwen-32B.py")
    runpy.run_path(str(script), run_name="__main__")
