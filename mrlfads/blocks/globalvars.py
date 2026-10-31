"""Global variable modules for MR-LFADS: shared signals across brain regions.

Global variables provide time-varying latent signals fed to all areas, enabling
cross-area coordination and modeling of shared behavioral or task-related dynamics.

Classes:
- EmptyGlobalVar: Placeholder (no global variables)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from mrlfads.utils.common_utils import HParams
from mrlfads.utils.torch_utils import GRUBase, BiGRUBase, ScaledLinear

class EmptyGlobalVar(nn.Module):
    """Placeholder global variable module (returns zeros).

    Used when no global variables are needed. Returns zero-dimensional tensors for gv_params and gv_samp.
    """
    def __init__(self, params, *args, **kwargs):
        super().__init__()
        self.params = params # area_params from MRLFADS
        self.hparams = HParams({'gv_dim': 0})
        self.area_names = list(self.params.keys())
        self.gv_prior = None
        self.variational = False
        
    def build(self, info, batch, *args, **kwargs):
        sessions = sorted(batch.keys()) 
        batch_sizes = [batch[s].encod_data[self.area_names[0]].size(0) for s in sessions]
        self.batch_size = sum(batch_sizes)
        self.device = batch[0].encod_data[self.area_names[0]].device
        
    def forward(self, t, sample=True, **kwargs):
        gv_params = torch.zeros(self.batch_size, 0, device=self.device)
        gv_samp = torch.zeros(self.batch_size, 0, device=self.device)
        return gv_params, gv_samp
    
