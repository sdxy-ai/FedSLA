#!/usr/bin/env python3
import torch
from scripts.fedsla_prox_utils import differentiable_prox_squared
p=torch.nn.Parameter(torch.tensor([1.,3.])); anchor=torch.tensor([0.,1.]); value=differentiable_prox_squared({'x':(p,anchor)})
assert float(value)==5.0
(0.5*2.0*value).backward(); assert torch.allclose(p.grad,torch.tensor([2.,4.]))
print('[FEDSLA-PROX MATH PASS]')
