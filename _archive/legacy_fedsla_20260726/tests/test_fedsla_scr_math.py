#!/usr/bin/env python3
import sys
from pathlib import Path as _Path
_ROOT=_Path(__file__).resolve().parents[1]
sys.path.insert(0,str(_ROOT))
import torch
from scripts.fedsla_scr_utils import jensen_shannon_matrix,build_spectral_route,moments_to_spectral_histogram
_,h=moments_to_spectral_histogram(torch.tensor([1.,0.,0.,0.],dtype=torch.float64),bands=8); assert abs(float(h.sum())-1)<1e-12 and bool((h>=0).all())
x=torch.tensor([[.7,.2,.1],[.7,.2,.1],[.1,.2,.7]],dtype=torch.float64); js=jensen_shannon_matrix(x); assert torch.allclose(js,js.T) and float(js[0,1])<1e-12 and float(js[0,2])>0
r=build_spectral_route(x,[1,2,3],temperature=.05,topk=2,mix_strength=.5); assert torch.allclose(r['mixed_route'].sum(1),torch.ones(3,dtype=torch.float64))
b=build_spectral_route(x,[1,2,3],temperature=.05,topk=2,mix_strength=0); assert torch.allclose(b['mixed_route'],torch.tensor([1/6,2/6,3/6],dtype=torch.float64).repeat(3,1)); print('[MATH PASS]')
