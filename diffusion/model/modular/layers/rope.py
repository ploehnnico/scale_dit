import torch
from torch import nn
import math
from k_diffusion.models.axial_rope import bounding_box, centers, make_grid
from k_diffusion.models.image_transformer_v2 import apply_rotary_emb, apply_rotary_emb_
#from diffusion.model.modular.layers.custom_rope import apply_rotary_emb, apply_rotary_emb_
from abc import ABC, abstractmethod

import numpy as np

class AbstractPosEnc(nn.Module, ABC):
    def __init__(self, d_head, n_heads):
        super().__init__()
        self.d_head = d_head
        self.n_heads = n_heads

    @abstractmethod
    def forward(self, pos):
        pass

    @abstractmethod
    def apply_emb(self, x, theta):
        pass


class NoPosEnc(AbstractPosEnc):

    def __init__(self, d_head, n_heads):
        super().__init__(d_head, n_heads)

    def forward(self, pos):
        return pos

    def apply_emb(self, x, theta):
        return x


class AxialRoPEBase(AbstractPosEnc):

    def __init__(self, d_head, n_heads, in_place=False):
        super().__init__(d_head, n_heads)
        self.in_place = in_place

    def apply_emb(self, x, theta):
        if self.in_place:
            return apply_rotary_emb_(x, theta)
        else:
            return apply_rotary_emb(x, theta)

    @abstractmethod
    def forward(self, pos):
        pass

class AxialRoPE2D_old(AxialRoPEBase):
    def __init__(self, dim, n_heads, learnable_freqs=False, relative_canvas=False):
        super().__init__(dim, n_heads, in_place=not learnable_freqs)
        self.learnable_freqs = learnable_freqs

        if relative_canvas:
            min_freq = math.pi
            max_freq = 10.0 * math.pi
        else:
            min_freq = 1 / 10_000
            max_freq = 1.0

        log_min = math.log(min_freq)
        log_max = math.log(max_freq)
        freqs = torch.stack([torch.linspace(log_min, log_max, n_heads * dim // 4 + 1)[:-1].exp()] * 2)
        self.freqs = nn.Parameter(freqs.view(2, dim // 4, n_heads).mT.contiguous(), requires_grad=learnable_freqs)

    def extra_repr(self):
        return f"dim={self.freqs.shape[-1] * 4}, n_heads={self.freqs.shape[-2]}"

    def forward(self, pos):
        theta_h = pos[..., None, 0:1] * self.freqs[0].to(pos.dtype)
        theta_w = pos[..., None, 1:2] * self.freqs[1].to(pos.dtype)
        return torch.cat((theta_h, theta_w), dim=-1)
    
class AxialRoPE2D(AxialRoPEBase):
    def __init__(
        self,
        dim,
        n_heads,
        learnable_freqs=False,
        relative_canvas=True,
        in_place=False,
        end_freq: float | None = None,
    ):
        super().__init__(dim, n_heads)

        if learnable_freqs:
            assert not in_place, "In-place RoPE with learnable frequencies is not supported"
        self.learnable_freqs = learnable_freqs

        if relative_canvas:
            assert end_freq is None, "End frequency is not supported for relative canvas"
            start_freq = math.pi
            end_freq = 10.0 * math.pi
        else:
            start_freq = 1.0
            if end_freq is None:
                end_freq = 1 / 10_000

        log_start = math.log(start_freq)
        log_end = math.log(end_freq)
        freqs = torch.stack([torch.linspace(log_start, log_end, n_heads * dim // 2 + 1)[:-1].exp()] * 2)
        #freqs = torch.stack([torch.linspace(log_start, log_end, n_heads * dim // 4 + 1)[:-1].exp()] * 2)
        self.freqs = nn.Parameter(freqs.view(2, dim // 2, n_heads).mT.contiguous(), requires_grad=learnable_freqs)
        #self.freqs = nn.Parameter(freqs.view(2, dim // 4, n_heads).mT.contiguous(), requires_grad=learnable_freqs)

    def extra_repr(self):
        return f"dim={self.freqs.shape[-1] * 4}, n_heads={self.freqs.shape[-2]}"

    def forward(self, pos):
        theta_h = pos[..., None, 0:1] * self.freqs[0].to(pos.dtype)
        theta_w = pos[..., None, 1:2] * self.freqs[1].to(pos.dtype)
        return torch.cat((theta_h, theta_w), dim=-1)
    
class RoPECustom(AxialRoPEBase):
    def __init__(
        self,
        dim,
        n_heads,
        learnable_freqs=False,
        relative_canvas=False,
        in_place=False,
        end_freq: float | None = None,
        ntk = False,
        ntk_factor = 1.,
        interpolation = True,
        frequency_aware = False,
        half = False,
        d_target=1,
        other = True,
        fact = 1.0
    ):
        super().__init__(dim, n_heads)

        if learnable_freqs:
            assert not in_place, "In-place RoPE with learnable frequencies is not supported"
        self.learnable_freqs = learnable_freqs

        if relative_canvas:
            assert end_freq is None, "End frequency is not supported for relative canvas"
            start_freq = math.pi
            end_freq = 10.0 * math.pi
        else:
            start_freq = 1.0
            if end_freq is None:
                end_freq = 1 / 10_000

        if half:
            d_head = n_heads * dim // 4
        else: 
            d_head = n_heads * dim // 2
        
        f_rope = torch.linspace(math.log(start_freq), math.log(end_freq), d_head + 1)[:-1].exp()

        if ntk and not frequency_aware:
            end_freq = end_freq * ntk_factor
            rope = torch.linspace(math.log(start_freq), math.log(end_freq), d_head + 1)[:-1].exp()
        
        elif ntk and frequency_aware:
            ntk_factor = np.exp(np.log(2. - (not relative_canvas) * 1.5) * d_head/d_target)
            #ntk_factor = np.exp(np.log(.5) * d_head/d_target)
            end_freq = end_freq * ntk_factor
            rope = torch.linspace(math.log(start_freq), math.log(end_freq), d_head + 1)[:-1].exp()
            if relative_canvas:
                rope = torch.minimum(2.*f_rope, rope)
            else:
                rope = torch.maximum(.5*f_rope, rope)
        elif other:
            start_freq = fact * start_freq
            end_freq = .5 * end_freq
            rope = 2.*torch.linspace(math.log(start_freq), math.log(end_freq), d_head + 1)[:-1].exp()
            rope = torch.minimum(rope, 2.*f_rope)
        elif interpolation and not relative_canvas:
            rope = .5*f_rope
        elif not interpolation and relative_canvas:
            rope = 2.*f_rope
        else:
            rope = f_rope

        freqs = torch.stack([rope] * 2)
        if half:
            self.freqs = nn.Parameter(freqs.view(2, d_head // n_heads, n_heads).mT.contiguous(), requires_grad=learnable_freqs)

    def extra_repr(self):
        return f"dim={self.freqs.shape[-1] * 4}, n_heads={self.freqs.shape[-2]}"

    def forward(self, pos):
        theta_h = pos[..., None, 0:1] * self.freqs[0].to(pos.dtype)
        theta_w = pos[..., None, 1:2] * self.freqs[1].to(pos.dtype)
        return torch.cat((theta_h, theta_w), dim=-1)
########################################################################################
class NTKAwareAxialRope2D(AxialRoPEBase):
    
    # b is teh rotary base: with theta_d = b**(-4*d/d_head), theta e {1,...,d_head/4}
    # default 10000 as in https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py
    # 
    def __init__(
        self,
        dim,
        n_heads,
        learnable_freqs=False,
        relative_canvas=False,
        in_place=False,
        end_freq: float | None = None,
        ntk_factor = 1.0,
        frequency_aware = False,
        image_size = 512,
        half = False,
        index = 25.0
    ):
        super().__init__(dim, n_heads)

        if half:
            h = 4
        else:
            h = 2
        if learnable_freqs:
            assert not in_place, "In-place RoPE with learnable frequencies is not supported"
        self.learnable_freqs = learnable_freqs

        if relative_canvas:
            assert end_freq is None, "End frequency is not supported for relative canvas"
            start_freq = math.pi
            end_freq = 10.0 * math.pi
        else:
            start_freq = 1.0
            if end_freq is None:
                end_freq = 1 / 10_000
        
        if frequency_aware:
            L = image_size / 2
            target_dim = 83 # ((dim * n_heads // 2) * np.log((2*math.pi) / L) - np.log(sstart_freq)) // (np.log(end_freq) - np.log(start_freq))
            ntk_factor = np.exp(256*np.log(.5) / index) # np.exp((dim * n_heads // 2)*np.log(.5)/ target_dim)

        end_freq_ntk = end_freq * ntk_factor

        log_start = math.log(start_freq)
        log_end = math.log(end_freq)
        log_end_ntk = math.log(end_freq_ntk)

        interpolation = 0.5 * torch.linspace(log_start, log_end, n_heads * dim // h + 1)[:-1].exp()
        ntk = torch.linspace(log_start, log_end_ntk, n_heads * dim // h + 1)[:-1].exp()
     
        freqs = torch.stack([torch.maximum(interpolation, ntk)] * 2)
        self.freqs = nn.Parameter(freqs.view(2, dim // h, n_heads).mT.contiguous(), requires_grad=learnable_freqs)
                
        ###################################

    def extra_repr(self):
        return f"dim={self.freqs.shape[-1] * 4}, n_heads={self.freqs.shape[-2]}"

    def forward(self, pos):
        theta_h = pos[..., None, 0:1] * self.freqs[0].to(pos.dtype)
        theta_w = pos[..., None, 1:2] * self.freqs[1].to(pos.dtype)
        return torch.cat((theta_h, theta_w), dim=-1)
    
def make_axial_pos_2d(
    h, w, pixel_aspect_ratio=1.0, align_corners=False, dtype=None, device=None, relative_pos=False, centered: bool = False
):
    if relative_pos:
        y_min, y_max, x_min, x_max = bounding_box(h, w, pixel_aspect_ratio)
    else:
        y_min, y_max, x_min, x_max = -h / 2, h / 2, -w / 2, w / 2

    if not centered:
        y_min, x_min = 0.0, 0.0
        if not relative_pos:
            y_max, x_max = h, w

    if align_corners:
        h_pos = torch.linspace(y_min, y_max, h, dtype=dtype, device=device)
        w_pos = torch.linspace(x_min, x_max, w, dtype=dtype, device=device)
    else:
        h_pos = centers(y_min, y_max, h, dtype=dtype, device=device)
        w_pos = centers(x_min, x_max, w, dtype=dtype, device=device)
    return make_grid(h_pos, w_pos)
##########################################
def make_axial_pos_2d_old(h, w, pixel_aspect_ratio=1.0, align_corners=False, dtype=None, device=None, relative_pos=True):
    if relative_pos:
        y_min, y_max, x_min, x_max = bounding_box(h, w, pixel_aspect_ratio)
    else:
        y_min, y_max, x_min, x_max = -h / 2, h / 2, -w / 2, w / 2

    if align_corners:
        h_pos = torch.linspace(y_min, y_max, h, dtype=dtype, device=device)
        w_pos = torch.linspace(x_min, x_max, w, dtype=dtype, device=device)
    else:
        h_pos = centers(y_min, y_max, h, dtype=dtype, device=device)
        w_pos = centers(x_min, x_max, w, dtype=dtype, device=device)
    return make_grid(h_pos, w_pos)

###################################

def make_axial_pos_2d_custom(h, w, pixel_aspect_ratio=1.0, align_corners=False, dtype=None, device=None, relative_pos=True):
    if relative_pos:
        # Adjust bounding box to range from -2 to 2
        y_min, y_max, x_min, x_max = -2, 2, -2, 2
    else:
        # This is an absolute positional range based on dimensions
        y_min, y_max, x_min, x_max = -h / 2, h / 2, -w / 2, w / 2

    if align_corners:
        h_pos = torch.linspace(y_min, y_max, h, dtype=dtype, device=device)
        w_pos = torch.linspace(x_min, x_max, w, dtype=dtype, device=device)
    else:
        h_pos = centers(y_min, y_max, h, dtype=dtype, device=device)
        w_pos = centers(x_min, x_max, w, dtype=dtype, device=device)

    return make_grid(h_pos, w_pos)

###################################
if __name__ == "__main__":

    rope = AxialRoPE2D(dim=32, n_heads=16, relative_canvas=False)

    print(rope)