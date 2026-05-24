# core/latent_upscaler.py
import os
import torch
import torch.nn as nn
from safetensors.torch import load_file
import config
import logging

class LatentUpscaler(nn.Module):
    """
    Original model architecture from City96 for latent upscaling.
    """
    def head(self):
        return [
            nn.Conv2d(self.chan, self.size, kernel_size=self.krn, padding=self.pad),
            nn.ReLU(),
            nn.Upsample(scale_factor=self.fac, mode="nearest"),
            nn.ReLU(),
        ]
        
    def core(self):
        layers = []
        for _ in range(self.depth):
            layers += [
                nn.Conv2d(self.size, self.size, kernel_size=self.krn, padding=self.pad),
                nn.ReLU(),
            ]
        return layers
        
    def tail(self):
        return [
            nn.Conv2d(self.size, self.chan, kernel_size=self.krn, padding=self.pad),
        ]

    def __init__(self, fac, depth=16):
        super().__init__()
        self.size = 64     
        self.chan = 4      
        self.depth = depth 
        self.fac = fac     
        self.krn = 3       
        self.pad = 1        

        self.sequential = nn.Sequential(
            *self.head(),
            *self.core(),
            *self.tail(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sequential(x)


class UpscalerManager:
    """Manager for handling latent upscaler models, including loading and initialization."""
    
    @staticmethod
    def load_model(factor = 2) -> LatentUpscaler:
        """
        Loads the latent upscaler model based on the specified factor
        """
        weights_path = os.path.join(config.LATENT_UPSCALERS_DIR, config.AI_UPSCALER_FILES[factor])
        
        upscaler = LatentUpscaler(fac=factor, depth=16)
        
        if os.path.exists(weights_path):
            logging.info(f"Loading latent upscaler model weights from: {weights_path}")
            state_dict = load_file(weights_path)
            upscaler.load_state_dict(state_dict, strict=True)
        else:
            logging.error(f" {config.AI_UPSCALER_FILES[factor]} not found!")
            raise FileNotFoundError(f"Model weights for factor {factor} not found!")

        return upscaler.to(config.DEVICE, dtype=config.TORCH_DTYPE)