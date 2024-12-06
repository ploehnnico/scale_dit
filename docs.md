# Documentation

## Literature
- [Rope](https://arxiv.org/pdf/2104.09864)
- [DiT](https://arxiv.org/abs/2212.09748)
- [ScaleCrafter](https://arxiv.org/abs/2310.07702)
- [Training-free Diffusion Model Adaptation](https://arxiv.org/abs/2306.08645)
- [Lumina-Next](https://arxiv.org/abs/2406.18583)


## Problem
Currently we are able to create up to 1024x1024px images directly from text to image models.
When we are trying to create images that are double or four times the size, the model starts creating multiple instances of the given subject from the prompt or even creates absurd object structures. 
For a prompt such as "a photo of a dog" we are getting multiple dog noses or eyes.
He et al. found that the core issue lies in how convolutional layers in the model have a limited "perception field," meaning they can only "see" and process a small part of the image at a time.
Proposed Solutions by he et al.:
- Re-dilation: Dynamically adjusts how much of the image each convolutional layer considers during the image generation process, enabling the model to handle larger resolutions better.
- Dispersed Convolution: A method to further improve how the model handles image details.
- Noise-damped Classifier-Free Guidance: Helps reduce noise during image generation, leading to better texture and detail.

With their solution they achive the keep the overall structure of an object (e.g. a house), but they still face the problem, that the objects the house is made of such as bricks appear in their original (trained-) size.
This results in e.g. to small bricks for the respective house. 

## Idea
Besides the classical U-Nat architecture there are text to image models based on a transformer architecture (DiT).
Additionally Rotary Position Embedding (RoPE) is a technique used in transformer models to help them understand the order of words or tokens in a sequence. Instead of adding fixed position information (like traditional positional embeddings), RoPE encodes positions by rotating the data in a way that preserves their relative positions mathematically. This allows the model to better handle long sequences and capture how words relate to each other, even when they are far apart.
The idea is now to use the RoPE technique to generate larger images without loosing the context and further, because of the relative positioning, to generate largers images with correctly scaled objects in the image, such as the bricks from the House.

## Approach
We first tried to recreate the problem ob object repetition, when genereting images, that are large the the images from the training data. 
In our case the trianihng data images are 256x256px.

### Images with intended Size

![A Photo Of A Dog 256px](images/PhotoOfADog256.png)
![A Photo of A House With A Brick Roof 256px](images/PhotoOfAHouseWithABrickRoof256.png)

### Images with double the intended Size

![A Photo Of A Dog 512px](images/PhotoOfADog512.png)
![A Photo of A House With A Brick Roof 512px](images/PhotoOfAHouseWithABrickRoof512.png)

Next we tried to manipulate the theta value from the RoPE in order to overcome this problem.
The Idea is for a image double in size the theta value has to be half the original value (one). 
For completness we tested also for to increse the value of theta.

### Theta Value Comparison on Images Double the Size (House)

![Theta Value Comparison](images/ThetaValueComparison.jpeg)


## 2. Step ToDo's

- array speichern nach ../../mount/MyDrive
- [Numpy Save Link](https://numpy.org/doc/stable/reference/generated/numpy.save.html)
- attention scale paper: attention_scale = lambda num_tokens : np.math.logn((num_tokens/4),num_tokens)
- other paper?
- CIP Pool 
- Log raum -> Lin raum in rope?
- Experimente:
    - seed mit 4 Bildern, 2 Motive; Nico: Landschaft, Hund; Linus: Haus, Portrait
    - Base, *2, theta plot, only attention scale, combination both (1.5 theta +others)