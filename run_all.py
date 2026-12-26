"""Run the whole pipeline in order: download, clean, model, figures, simulation."""
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent / "code"

subprocess.run([sys.executable, str(CODE / "01_get_data.py")], check=True)

for nb in ["02_clean", "03_model", "04_figures", "05_simulation"]:
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                    "--execute", "--inplace", str(CODE / f"{nb}.ipynb")], check=True)