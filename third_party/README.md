# Upstream code

pipeline_flux2_klein_inpaint.py is the exact archived inpainting file used in the research Diffusers 0.38.0 environment. Copyright Black Forest Labs and The HuggingFace Team. The Apache-2.0 license is included as LICENSE-diffusers.

src/klein_loader.py loads this file under the Diffusers package namespace so relative imports resolve. It uses the rest of the installed diffusers==0.38.0 package. Keeping this 60 KB file avoids copying the whole library and pins the inpainting behavior used in the experiments.

Original third-party copyright headers remain in the file. LaMa, Qwen and FLUX model weights are separate dependencies. No blanket project license is applied to those models or this upstream file.
