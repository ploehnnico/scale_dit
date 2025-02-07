# Practical Image & Vision Synthesis - Scale extrapolation in diffusion transformers

This repository provides an implementation of training-free image scaling techniques in Diffusion Transformers. Instead of requiring additional training or fine-tuning, these methods leverage modifications to Rotary Position Embeddings (RoPE) and attention scaling to improve the generation of higher-resolution images while reducing duplication artifacts and aliasing.

### Goal

The goal is to generate images bigger than the training image size without retraining of the model. This can be naively achieved by scaling up the size of the input vector.

### Problem

Naively scaling up the image results in blurry images, artifacts and doublication effects.
![](images/problem.png)

### Key Methods
We identiy the reason for these behaviours as the impact the rescaling of the image size has on the positional embeddings and investigate several methods to alleviate these issues.

- **Linear theta rescaling**: Naively bringing back the positional grid to the normal range by linearly scaling the frequency vector.
- **NTK-Aware RoPE**: Balances interpolation and extrapolation effects based on NTK methods.
- **Frequency-Aware RoPE**: Ensures appropriate frequency scaling to maintain spatial coherence.
- **Attention Scaling**: Dynamically adjusts attention entropy to prevent information loss when increasing resolution.

These techniques enable effective image size extrapolation without requiring additional training, improving computational efficiency and enhancing image quality.

![](images/result.png)
# Disclaimer
All results can be found in the [notebook folder](/notebooks). 

We have developed a plug-and-play solution using a Google Colab notebook. Similar to Jupyter notebooks, our implementation consists of two separate notebooks: an UnCLIP notebook and a T2I notebook.

Due to limited GPU resources, we have optimized this solution specifically for Google Colab. However, it is also possible to run the notebooks in a local Jupyter environment. In that case, you will need to set up your own environment following the instructions provided in this document.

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
