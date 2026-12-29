"""Strict-deterministic MaxPool3d backward via CPU; unchanged pool semantics.

Why: PyTorch CUDA max_pool3d_with_indices_backward may lack a deterministic
implementation on some PyTorch/CUDA installations. This module changes only
where the parameter-free max-pool operation executes while autograd remains
connected to the original GPU inputs. It does NOT change max to average.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class CPUBackwardMaxPool3d(nn.Module):
    def __init__(self, original: nn.MaxPool3d):
        super().__init__()
        if not isinstance(original, nn.MaxPool3d):
            raise TypeError(f"Expected nn.MaxPool3d, got {type(original).__name__}")
        if original.return_indices:
            raise ValueError("This wrapper expects return_indices=False")
        self.kernel_size = original.kernel_size
        self.stride = original.stride
        self.padding = original.padding
        self.dilation = original.dilation
        self.ceil_mode = original.ceil_mode

    def forward(self, x):
        # CPU max_pool3d backward has a deterministic implementation. Two
        # device copies remain in the autograd graph, so gradients reach the
        # preceding GPU convolution layers normally.
        if x.is_cuda and torch.is_grad_enabled() and x.requires_grad:
            x_cpu = x.to('cpu')
            y_cpu = F.max_pool3d(x_cpu, self.kernel_size, self.stride,
                                 self.padding, self.dilation, self.ceil_mode)
            return y_cpu.to(x.device)
        # CPU training / gradient-free CUDA inference: unchanged native op.
        return F.max_pool3d(x, self.kernel_size, self.stride,
                            self.padding, self.dilation, self.ceil_mode)


def replace_model_pools(model):
    replacements = []
    for name in ('maxpool1', 'maxpool2'):
        layer = getattr(model, name)
        if not isinstance(layer, nn.MaxPool3d):
            raise TypeError(f"Expected model.{name} to be nn.MaxPool3d")
        setattr(model, name, CPUBackwardMaxPool3d(layer))
        replacements.append(name)
    return replacements
