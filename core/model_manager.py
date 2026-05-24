import logging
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

    @staticmethod
    def get_available_models() -> list:
        """
        Scans the cache directory and checkpoints folder for available models, returning a list of model names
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

    @staticmethod
    def get_pipeline(model_file: str, vae_file: str = None, sampler_name: str = "CustomEuler") -> StableDiffusionPipeline:
        """
        Returns StableDiffusionPipeline according to settings.
        """
        model_path = path.join(config.CHECKPOINT_MODELS_DIR, model_file)

        if path.exists(model_path) and (model_path.endswith('.ckpt') or model_path.endswith('.safetensors')):
            pipe = StableDiffusionPipeline.from_single_file(
                model_path,
                torch_dtype=config.TORCH_DTYPE
            )
            logging.info(f"Model '{model_file}' loaded successfully.")
            # Load scheduler
            scheduler_class = ModelManager.SAMPLER_MAP.get(sampler_name, EulerDiscreteScheduler)
            pipe.scheduler = scheduler_class.from_config(pipe.scheduler.config)

            
        else:
            logging.error(f"Model '{model_file}' not found.")
            raise ValueError(f"Model '{model_file}' not found.")

        # Loading custom VAE
        if vae_file:
            vae_path = path.join(config.VAE_MODELS_DIR, vae_file)
            try:
                logging.info(f"Loading custom VAE: {vae_path} ...")

                if path.exists(vae_path) and (vae_path.endswith('.pt') or vae_path.endswith('.ckpt') or vae_path.endswith('.safetensors')):
                    vae = AutoencoderKL.from_single_file(
                        vae_path,
                        torch_dtype=config.TORCH_DTYPE
                    )
                    pipe.vae = vae
                    logging.info("Custom VAE successfully integrated into the pipeline.")
                else:
                    logging.warning(f"Custom VAE file not found or unsupported format: {vae_path}. Using default VAE from checkpoint.")    
            except Exception as e:
                logging.error(f"Failed to load custom VAE: {e}")
                logging.warning("Process continues with the default VAE model.")

        # Optimizations
        if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
            pipe.safety_checker = None
    
        pipe = pipe.to(config.DEVICE)

        pipe.enable_attention_slicing()
        pipe.enable_vae_tiling()

        try:
            pipe.unet.set_attn_processor(AttnProcessor2_0())
            print("Using sdpa...")
        except Exception:
            try:
                pipe.enable_xformers_memory_efficient_attention()
                print("Using xformers...")
            except Exception:
                pass
        
        return pipe
    
# if __name__ == "__main__":
#     logging.basicConfig(
#         level=logging.INFO,
#         format="%(asctime)s [%(levelname)s] %(message)s",
#         datefmt="%H:%M:%S",
#         force=True
#     )