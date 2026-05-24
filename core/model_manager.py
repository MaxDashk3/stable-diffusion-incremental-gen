import logging
import gc
import torch
import os
from diffusers import (
    StableDiffusionPipeline, 
    AutoencoderKL,
    DDIMScheduler,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler
)
import config
from os import path
from pathlib import Path
from diffusers.models.attention_processor import AttnProcessor2_0
from core.custom_euler_sampler import CustomEulerSampler

class ModelManager:
    SAMPLER_MAP = {
        "DDIM": DDIMScheduler,
        "Euler": EulerDiscreteScheduler,
        "CustomEuler": CustomEulerSampler    
    }

    # CACHE
    _current_pipe = None
    _current_model_name = None
    _current_vae_name = None
    _current_sampler_name = None
    _default_base_vae = None

    @staticmethod
    def get_available_models() -> list:
        """
        Scans the folder for available models, returning a list of model names
        """
        available_models = []
        checkpoint_dir = Path(config.CHECKPOINT_MODELS_DIR)
        if checkpoint_dir.exists():
            for file in checkpoint_dir.iterdir():
                if file.suffix in ('.ckpt', '.safetensors'):
                    available_models.append(file)

        return sorted(available_models)

    @staticmethod
    def get_available_vaes() -> list:
        """
        Scans the VAE models directory for available VAE files, returning a list of VAE names
        """
        available_vaes = []
        vae_dir = Path(config.VAE_MODELS_DIR)
        if vae_dir.exists():
            for file in vae_dir.iterdir():
                if file.suffix in ('.ckpt', '.safetensors', '.pt'):
                    available_vaes.append(file)

        return sorted(available_vaes)

    @classmethod
    def get_pipeline(cls, model_file: str, vae_file: str = None, sampler_name: str = "CustomEuler") -> StableDiffusionPipeline:
        """
        Returns StableDiffusionPipeline according to settings, using VRAM cache.
        """
        # 1. Model
        if cls._current_model_name != model_file:
            logging.info(f"Base model changed. Freeing VRAM and loading '{model_file}'...")
            
            # Clear old memory
            if cls._current_pipe is not None:
                del cls._current_pipe
                del cls._default_base_vae
                cls._current_pipe = None
                cls._default_base_vae = None
                gc.collect()
                torch.cuda.empty_cache()

            # Load new base model
            model_path = path.join(config.CHECKPOINT_MODELS_DIR, model_file)
            if not path.exists(model_path):
                raise ValueError(f"Model '{model_file}' not found.")

            cls._current_pipe = StableDiffusionPipeline.from_single_file(
                model_path,
                torch_dtype=config.TORCH_DTYPE
            ).to(config.DEVICE)
            
            # Backup the default VAE so we can restore it later if needed
            cls._default_base_vae = cls._current_pipe.vae
            
            # Reset trackers
            cls._current_model_name = model_file
            cls._current_vae_name = "DEFAULT_JUST_LOADED" # Force a VAE check below
            cls._current_sampler_name = None

            # Apply Optimizations (xformers/sdpa, slicing)
            cls._apply_optimizations(cls._current_pipe)


        # 2. VAE 
        if cls._current_vae_name != vae_file:
            if vae_file is None:
                # User wants the default VAE that came with the checkpoint
                logging.info("Restoring default checkpoint VAE...")
                cls._current_pipe.vae = cls._default_base_vae
            else:
                # User wants a custom VAE
                vae_path = path.join(config.VAE_MODELS_DIR, vae_file)
                try:
                    logging.info(f"Swapping to custom VAE: {vae_path}")
                    new_vae = AutoencoderKL.from_single_file(
                        vae_path, 
                        torch_dtype=config.TORCH_DTYPE
                    ).to(config.DEVICE)
                    
                    # Overwrite the pipeline's active VAE
                    cls._current_pipe.vae = new_vae
                    
                    # Clean up old VAE memory (but keep the _default_base_vae safe!)
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception as e:
                    logging.error(f"Failed to load VAE '{vae_file}': {e}. Reverting to default.")
                    cls._current_pipe.vae = cls._default_base_vae
                    vae_file = None # Reset tracker to default
                    
            cls._current_vae_name = vae_file
            cls._current_pipe.enable_vae_tiling() # Re-apply tiling to the new VAE


        # 3. Sampler
        if cls._current_sampler_name != sampler_name:
            logging.info(f"Swapping Sampler to '{sampler_name}'...")
            scheduler_class = cls.SAMPLER_MAP.get(sampler_name, CustomEulerSampler)
            
            # Re-instantiate the new scheduler using the pipeline's base config
            cls._current_pipe.scheduler = scheduler_class.from_config(cls._current_pipe.scheduler.config)
            
            cls._current_sampler_name = sampler_name


        # Ensure safety checker is disabled
        if hasattr(cls._current_pipe, "safety_checker"):
            cls._current_pipe.safety_checker = None

        return cls._current_pipe


    @staticmethod
    def _apply_optimizations(pipe):
        """Helper function to keep the main logic clean"""
        pipe.enable_attention_slicing()
        try:
            pipe.unet.set_attn_processor(AttnProcessor2_0())
            print("Using sdpa...")
        except Exception:
            try:
                pipe.enable_xformers_memory_efficient_attention()
                print("Using xformers...")
            except Exception:
                pass