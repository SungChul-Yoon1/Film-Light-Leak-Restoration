"""Load the archived upstream inpainting pipeline with its relative imports."""
import importlib.util
from pathlib import Path
import sys

name = "diffusers.pipelines.flux2.film_klein_inpaint"
path = Path(__file__).resolve().parents[1] / "third_party/pipeline_flux2_klein_inpaint.py"
spec = importlib.util.spec_from_file_location(name, path)
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
Flux2KleinInpaintPipeline = module.Flux2KleinInpaintPipeline
