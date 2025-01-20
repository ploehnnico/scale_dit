# Documentation

## Literature
- [Rope](https://arxiv.org/pdf/2104.09864)
- [DiT](https://arxiv.org/abs/2212.09748)
- [ScaleCrafter](https://arxiv.org/abs/2310.07702)
- [Training-free Diffusion Model Adaptation](https://arxiv.org/abs/2306.08645)
- [Lumina-Next](https://arxiv.org/abs/2406.18583)
- [YaRN](https://arxiv.org/abs/2309.00071)
- [HDit](https://arxiv.org/abs/2401.11605)
- [NTK-Aware Scaled RoPE](https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/)
- [Dynamically Scaled RoPE](https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/)

## Problem

Currently, we can generate images up to 1024x1024 pixels using text-to-image models. However, when attempting to create images twice or four times larger, the models often produce multiple instances of the subject or generate distorted object structures.

For example, when using the prompt "a photo of a dog," the output might include multiple dog noses, eyes, or even a second head. He et al. identified the core issue as the limited "perception field" of convolutional layers, which means they can only process a small portion of the image at a time.

Proposed Solutions by He et al.:

- Re-dilation: Dynamically adjusts the area each convolutional layer processes, allowing better handling of larger resolutions.
- Dispersed Convolution: Improves the model's ability to process image details.
- Noise-Damped Classifier-Free Guidance: Reduces noise during generation, enhancing texture and detail.

While their solution preserves the overall object structure (e.g., a house), they encountered scaling issues where components like bricks appeared in their original, trained sizes, leading to objects with disproportionately small parts.

## Idea
In addition to classical U-Net architectures, transformer-based models like DiT offer an alternative. Rotary Position Embedding (RoPE) is a technique in transformer models that encodes positional information by rotating data, enabling better handling of long sequences. The goal is to apply RoPE for generating larger images without losing context and ensuring correctly scaled objects, such as appropriately sized bricks for a house.

## Approach
We first attempted to replicate the issue of object repetition when generating images larger than the training data size (256x256 pixels).
Images with Intended Size

### Images with intended Size

![A Photo Of A Dog 256px](images/PhotoOfADog256.png)
![A Photo of A House With A Brick Roof 256px](images/PhotoOfAHouseWithABrickRoof256.png)

### Images with double the intended Size

![A Photo Of A Dog 512px](images/PhotoOfADog512.png)
![A Photo of A House With A Brick Roof 512px](images/PhotoOfAHouseWithABrickRoof512.png)

We then experimented with manipulating the theta value in RoPE to address this issue. The hypothesis was that for an image double the size, the theta value should be halved. For completeness, we also tested increasing the theta value.

### Theta Value Comparison on Images Double the Size (House)

![Theta Value Comparison](images/ThetaValueComparison.jpeg)


## Insights
- We were unable to replicate the issue of multiple object instances. Instead, our results showed artifacts while maintaining the object's overall structure.

- Adjusting the theta frequencies (RoPE scale) had a similar effect to scaling the grid due to the following function:

``` 
class AxialRoPE2D(AxialRoPEBase)
[...]

def forward(self, pos):
        theta_h = pos[..., None, 0:1] * self.freqs[0].to(pos.dtype)
        theta_w = pos[..., None, 1:2] * self.freqs[1].to(pos.dtype)
        return torch.cat((theta_h, theta_w), dim=-1) 
```

This relationship has not been formally verified but is evident from the multiplication operation.

We also considered transforming logarithmic space into linear space but have not yet tested this approach:

```
class AxialRoPE2D(AxialRoPEBase)
[...]

 log_min = math.log(min_freq)
        log_max = math.log(max_freq)
        freqs = torch.stack([torch.linspace(log_min, log_max, n_heads * dim // 4 + 1)[:-1].exp()] * 2)
```

## Recreate Images with different RoPE
To ensure consistency, we saved one z-tensor (seed) for each test case. We tested four motifs:

- brick house
- portrait
- dog
- landscape

![Brick House Base 64](images/BrickHouse/BrickHouse_64.png)
![Portrait Base 64](images/Portrait/Portrait_64.png)

We then adjusted the theta value (RoPE scale) and plotted the results:

![Brick House Matplot RoPE Scale](images/BrickHouse/BrickHouse_64_thetaDiff.png)

![Portrait Matplot RoPE Scale](images/Portrait/Portrait_64_thetaDiff.png)


## Idea

Summary of [Training-free Diffusion Model Adaptation](https://arxiv.org/abs/2306.08645):

Diffusion models excel in text-to-image synthesis but struggle with generating images of varying sizes and aspect ratios, leading to defects like incomplete details at low resolutions and disorganized repetition at high resolutions. This paper identifies a statistical relationship between attention entropy and token quantity, revealing how spatial information aggregation affects these issues. To address this, the authors propose a scaling factor that adjusts attention entropy, improving visual fidelity, image quality, and text alignment across resolutions. The method achieves these enhancements without requiring additional training or fine-tuning.

We applied their suggested adjustments to the attention scale, based on Figure 2 from the paper:

![Lin et al. Fig 2](images/LinEtAlFig2.png)

Our results:

![Brickhouse with adjusted attention scale](images/BrickHouse/BrickHouse_R1_AttScalePaper.png)

![Portrait with adjusted attention scale](images/Portrait/Portrait_R1_AttScalePaper.png)

## Combining RoPE-Scale (R) and Attention-Scale (A)

### Brick House
#### R1.0 A1.5
![](images/BrickHouse/BrickHouse_R1_A15.png)
#### R1.0 A0.5
![](images/BrickHouse/BrickHouse_R1_A05.png)
#### R1.0 A1.1
![](images/BrickHouse/BrickHouse_R1_A11.png)
#### R1.1 A1.0
![](images/BrickHouse/BrickHouse_R11_A10.png)
#### R1.2 A1.5
![](images/BrickHouse/BrickHouse_R12_A15.png)
#### R1.5 A1.2
![](images/BrickHouse/BrickHouse_R15_A12.png)
#### R1.5 A2.0
![](images/BrickHouse/BrickHouse_R15_A20.png)
#### R1.5 A (Paper)
![](images/BrickHouse/BrickHouse_R15_AttScalePaper.png)


### Portrait
#### R1.0 A1.5
![](images/Portrait/Portrait_R1_A15.png)
#### R1.0 A0.5
![](images/Portrait/Portrait_R1_A05.png)
#### R1.0 A1.1
![](images/Portrait/Portrait_R1_A11.png)
#### R1.1 A1.0
![](images/Portrait/Portrait_R11_A10.png)
#### R1.2 A1.5
![](images/Portrait/Portrait_R12_A15.png)
#### R1.5 A1.2
![](images/Portrait/Portrait_R15_A12.png)
#### R1.5 A2.0
![](images/Portrait/Portrait_R15_A20.png)
#### R1.5 A (Paper)
![](images/Portrait/Portrait_R15_AttScalePaper.png)


## Next Step

Summary of [Lumina-Next](https://arxiv.org/abs/2406.18583)


## ToDo's

- array speichern nach ../../mount/MyDrive
- [Numpy Save Link](https://numpy.org/doc/stable/reference/generated/numpy.save.html)
- attention scale paper: attention_scale = lambda num_tokens : np.math.logn((num_tokens/4),num_tokens)
- other paper?
- CIP Pool 
- Log raum -> Lin raum in rope?
- Experimente:
    - seed mit 4 Bildern, 2 Motive; Nico: Landschaft, Hund; Linus: Haus, Portrait
    - Base, *2, theta plot, only attention scale, combination both (1.5 theta +others)
 

## Yarn 

The Yarn paper explains that Rotary Position Embeddings (RoPE) encode positional information using sinusoidal rotations. The frequencies for RoPE are determined by the formula:

\[
\theta_d = b^{-2d / |D|}
\]

Where:
- \( d \) is the hidden dimension index.
- \( |D| \) is the total dimensionality of the model's embedding space.
- \( b = 10000 \) is the base frequency scaling factor.

This configuration results in a geometric progression of frequencies across the embedding dimensions:
- **Lower dimensions** are associated with **higher frequencies** (short wavelengths), capturing local positional information.
- **Higher dimensions** are associated with **lower frequencies** (long wavelengths), capturing longer-range dependencies.

The wavelength (\( \lambda_d \)) for each dimension is given by:

\[
\lambda_d = \frac{2\pi}{\theta_d} = 2\pi b^{2d / |D|}
\]

This wavelength defines how many tokens are required for a full rotation in the embedding space for a particular dimension. By assigning frequencies in this way, RoPE effectively encodes relative positional information within the embedding space.

