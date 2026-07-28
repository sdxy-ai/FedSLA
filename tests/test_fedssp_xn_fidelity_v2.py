#!/usr/bin/env python3
import torch
from openfgl.flcore.fedssp_xn.model import FedSSPXNModel

for activation in ['none','tanh']:
    model=FedSSPXNModel(input_dim=8,hidden_dim=64,output_dim=3,num_layers=2,heads=4,dropout=0.0,gain_activation=activation)
    values=torch.linspace(0,2,64)
    gains=model.spectral_gains(values)
    assert gains.shape==(64,4)
    assert torch.isfinite(gains).all()
print('[FEDSSP-XN FIDELITY V2 PASS]')
