# Practical Image & Vision Synthesis - Scale extrapolation in diffusion transformers

# Disclaimer

We have developed a plug-and-play solution using a Google Colab notebook. Similar to Jupyter notebooks, our implementation consists of two separate notebooks: an UnCLIP notebook and a T2I notebook.

Due to limited GPU resources, we have optimized this solution specifically for Google Colab. However, it is also possible to run the notebooks in a local Jupyter environment. In that case, you will need to set up your own environment following the instructions provided in this document.

[Documentation](./docs.md)

# Diffusion
Basics codebase for inference on CompVis internal diffusion transformer checkpoints. Do not distribute.

## Setup
- Install PyTorch, at least v2.5 
- Install [k-diffusion](https://github.com/crowsonkb/k-diffusion) from source by cloning and running `pip install -e .` (optionally with `--config-settings editable_mode=strict` to get linter support in VSCode) in the repo root
- Install all the required packages: `pip install -r requirements.txt`

## Checkpoints
You can download the t2i and unclip checkpoint from [here](https://drive.google.com/drive/folders/1-cpr37zf_O7OBsj3a0a_s2f_hXw_s29D?usp=sharing).

## Sampling
There are example sampling notebooks available in the `notebooks` folder.


## Code Credit
- A lot of model code is adapted from k-diffusion by Katherine Crowson (MIT)
