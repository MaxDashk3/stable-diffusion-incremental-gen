import math
import torch
import torch.nn.functional as F
import logging
from tqdm import tqdm
from diffusers import StableDiffusionPipeline
from core.upscale_scheduler import UpscaleScheduler
from core.latent_upscaler import UpscalerManager, LatentUpscaler
from core.image_utils import ImageUtils
from compel import Compel

class ProgressiveUpscalePipeline:
    def __init__(self, pipe: StableDiffusionPipeline):
        self.pipe = pipe
        self.device = pipe.device
        self.dtype = pipe.unet.dtype
        self.upscaler_cache = {}

    def _get_upscaler(self, factor: float) -> LatentUpscaler:
        if factor not in self.upscaler_cache:
            logging.info(f"Initializing and caching LatentUpscaler for factor {factor}x")
            self.upscaler_cache[factor] = UpscalerManager.load_model(factor=factor)
        return self.upscaler_cache[factor]
    import torch

    @staticmethod
    def debug_sigmas(scheduler, timesteps):
        print(f"{'Step':<6} | {'Timestep':<10} | {'Sigma':<10}")
        print("-" * 30)
        for i, t in enumerate(timesteps):
            sigma = scheduler.sigmas[int(i)] 
            print(f"{i:<6} | {t:<10.1f} | {sigma:<10.4f}")

    
    @staticmethod
    def sharpen_latent(latents: torch.Tensor, strength: float = 0.15) -> torch.Tensor:
        """
        Applies a 2D sharpening filter to latent tensors.
        """
        if strength <= 0.0:
            return latents
            
        channels = latents.shape[1]
        
        # 3x3 Laplacian sharpening kernel
        kernel = torch.tensor([
            [ 0, -1,  0],
            [-1,  5, -1],
            [ 0, -1,  0]
        ], dtype=latents.dtype, device=latents.device)
        
        kernel = kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        
        # Replicate padding prevents edge artifacts during convolution
        padded = F.pad(latents, (1, 1, 1, 1), mode='replicate')
        
        sharpened = F.conv2d(padded, kernel, groups=channels)
        return (1.0 - strength) * latents + strength * sharpened


    @torch.no_grad()
    def generate(
        self, 
        prompt: str, 
        negative_prompt: str,
        target_res: tuple[int, int], 
        num_inference_steps: int,
        guidance_scale: float,
        upscale_factor: float = None,
        upscale_start_step: int = None, 
        noise_amount: float = None,
        clip_skip: int = 0,
        save_intermediates: bool = False,
        return_metadata: bool = False,
        generator: torch.Generator = None,
        callback_on_step_end = None,
        sharpening = 0.02
    ):
        """
        Generates an image using the progressive upscale pipeline. If not enough arguments are passed falls back to plain generation.
        Returns image or (image, metadata) tuple depending on return_metadata flag
        """
        import config

        if clip_skip > 1:
            clip_layers = self.pipe.text_encoder.text_model.encoder.layers
            self.pipe.text_encoder.text_model.encoder.layers = clip_layers[:-clip_skip]

        if not (upscale_factor and upscale_start_step and noise_amount):
            image_and_data = self._plain_generate(prompt, negative_prompt, target_res, num_inference_steps, guidance_scale, clip_skip, generator, callback_on_step_end)
            # returning pipeline's clip skip back to normal for future generations
            if clip_skip > 1:
                self.pipe.text_encoder.text_model.encoder.layers = clip_layers
            if return_metadata:
                return image_and_data
            return image_and_data[0]
        
        if generator:
            seed = generator.initial_seed()
        else:
            seed = torch.initial_seed()
        

        metadata = {'prompt': prompt,
                    'negative_prompt': negative_prompt, 
                    'target_res': target_res, 
                    'num_inference_steps': num_inference_steps,
                    'guidance_scale': guidance_scale,
                    'upscale_factor': upscale_factor,
                    'upscale_start_step': upscale_start_step, 
                    'noise_amount': noise_amount,
                    'clip_skip': clip_skip,
                    'seed': seed,
                    'sharpening': sharpening
                }
        # Preparations
        init_w, init_h = UpscaleScheduler._calculate_initial_resolution(target_res, getattr(config, "BASE_MODEL_RESOLUTION", 512))
        playbook = UpscaleScheduler.get_schedule(
            target_res=target_res, 
            total_steps=num_inference_steps, 
            factor=upscale_factor, 
            upscale_start_step=upscale_start_step, 
            noise_amount=noise_amount
        )
        custom_timesteps = UpscaleScheduler.generate_timesteps_from_playbook(playbook=playbook, device=self.device)
        
        compel = Compel(tokenizer=self.pipe.tokenizer, text_encoder=self.pipe.text_encoder)
        # Encode Prompts (CFG Setup)
        cond_embeds = compel(prompt)
        uncond_embeds = compel(negative_prompt)
        [cond_embeds, uncond_embeds] = compel.pad_conditioning_tensors_to_same_length([cond_embeds, uncond_embeds])

        encoder_hidden_states = torch.cat([uncond_embeds, cond_embeds], dim=0)

        # Prepare Initial Base Latents
        self.pipe.scheduler.set_timesteps(device=self.device, timesteps=custom_timesteps)
        # ProgressiveUpscalePipeline.debug_sigmas(self.pipe.scheduler, custom_timesteps)

        latents = self.pipe.prepare_latents(
            1, self.pipe.unet.config.in_channels, init_h, init_w,
            self.dtype, self.device, generator=generator
        )

        vae_scale = self.pipe.vae.config.scaling_factor
        global_step_idx = 0

        # Init progress bar
        total_inference_steps = sum(phase["steps_to_run"] for phase in playbook)
        pbar = tqdm(total=total_inference_steps, desc="Generating Image", unit="step")

        # Iterating pipeline stages
        for phase in playbook:
            logging.info(f"Starting Phase: {phase['phase']}")
            
            if phase["phase"] != "base":
                logging.info(f"Upscaling latents...")
                
                # Removing UNet scaling
                latents = latents / vae_scale

                # adding some noise pre-upscale
                # noise = torch.randn_like(latents, device=self.device, dtype=self.dtype, generator=generator)
                # jump_timestep = torch.tensor([custom_timesteps[global_step_idx]], device=self.device)
                # latents = self.pipe.scheduler.add_noise(
                #     original_samples=latents,
                #     noise=noise,
                #     timesteps=jump_timestep,

                # )                
                # Upscaling

                upscaler = self._get_upscaler(factor=upscale_factor)
                latents = upscaler(latents)

                
                # sharpening the image
                if sharpening:
                    latents = self.sharpen_latent(latents, sharpening)


                if save_intermediates and config.SAVE_DETAILED_INTERMEDIATE_DATA:
                    image = self.pipe.vae.decode(latents, return_dict=False)[0]
                    image = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
                    ImageUtils.save(image, config.OUTPUTS_DIR, metadata)

                # Returning UNet scaling
                latents = latents * vae_scale

                # Adding new noise
                noise = torch.randn_like(latents, device=self.device, dtype=self.dtype, generator=generator)

                jump_timestep = torch.tensor([custom_timesteps[global_step_idx]], device=self.device)

                # Let the scheduler calculate sigma and add the noise correctly
                latents = self.pipe.scheduler.add_noise(
                    original_samples=latents,
                    noise=noise,
                    timesteps=jump_timestep,

                )
                logging.info("Successfully upscaled and added noise")

            # Denoising loop
            for _ in range(phase["steps_to_run"]):
        
                # Pull the current timestep from our master schedule using our global counter
                t = self.pipe.scheduler.timesteps[global_step_idx]
                
                # Standard UNet / CFG calculation
                latent_model_input = torch.cat([latents] * 2) if guidance_scale > 1.0 else latents
                latent_model_input = self.pipe.scheduler.scale_model_input(latent_model_input, t)
                
                noise_pred = self.pipe.unet(latent_model_input, t, encoder_hidden_states=encoder_hidden_states).sample
                    
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                
                latents = self.pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                
                # Move the global counter forward by 1
                global_step_idx += 1
                pbar.update(1)

                # callback hook
                if callback_on_step_end is not None:
                    callback_on_step_end(self.pipe, global_step_idx - 1, t, {})

            if save_intermediates:
                image = self.pipe.vae.decode(latents / vae_scale, return_dict=False)[0]
                image = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
                ImageUtils.save(image, config.OUTPUTS_DIR, metadata)


        pbar.close()

        logging.info("Decoding latents...")
        if torch.isnan(latents).any() or torch.isinf(latents).any():
            logging.error("CRITICAL: Latents exploded!")
            # Find where it exploded
            logging.error(f"Latent stats: Mean {latents.mean()}, Max {latents.max()}, Min {latents.min()}")
        image = self.pipe.vae.decode(latents / vae_scale, return_dict=False)[0]
        image = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
        
        if image.size != target_res:
            image = image.resize(target_res, resample=3)

        # returning pipeline's clip skip back to normal for future generations
        if clip_skip > 1:
            self.pipe.text_encoder.text_model.encoder.layers = clip_layers

        if return_metadata:
            return (image, metadata)
        return image
    
    @torch.no_grad()
    def _plain_generate(
        self, 
        prompt: str, 
        negative_prompt: str,
        target_res: tuple[int, int], 
        num_inference_steps: int,
        guidance_scale: float,
        clip_skip:int = 0,
        generator: torch.Generator = None,
        callback_on_step_end = None
    ):
        compel = Compel(tokenizer=self.pipe.tokenizer, text_encoder=self.pipe.text_encoder)
        # Encode Prompts (CFG Setup)
        cond_embeds = compel(prompt)
        uncond_embeds = compel(negative_prompt)
        [cond_embeds, uncond_embeds] = compel.pad_conditioning_tensors_to_same_length([cond_embeds, uncond_embeds])

        encoder_hidden_states = torch.cat([uncond_embeds, cond_embeds], dim=0)

        

        # Prepare Initial Base Latents
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)

        init_w, init_h = target_res

        latents = self.pipe.prepare_latents(
            1, self.pipe.unet.config.in_channels, init_h, init_w,
            self.dtype, self.device, generator=generator
        )

        vae_scale = self.pipe.vae.config.scaling_factor
        
        # Denoising loop
        for step in tqdm(range(num_inference_steps), desc="Generating image..."):
    
            # Pull the current timestep from our master schedule using our global counter
            t = self.pipe.scheduler.timesteps[step]
            
            # Standard UNet / CFG calculation
            latent_model_input = torch.cat([latents] * 2) if guidance_scale > 1.0 else latents
            latent_model_input = self.pipe.scheduler.scale_model_input(latent_model_input, t)
            
            with torch.no_grad():
                noise_pred = self.pipe.unet(latent_model_input, t, encoder_hidden_states=encoder_hidden_states).sample
                
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            
            latents = self.pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            
            # callback hook
            if callback_on_step_end is not None:
                callback_on_step_end(self.pipe, step, t, {})
            


        logging.info("Decoding latents...")
        if torch.isnan(latents).any() or torch.isinf(latents).any():
            logging.error("CRITICAL: Latents exploded!")
            # Find where it exploded
            logging.error(f"Latent stats: Mean {latents.mean()}, Max {latents.max()}, Min {latents.min()}")
        image = self.pipe.vae.decode(latents / vae_scale, return_dict=False)[0]
        image = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
        
        if image.size != target_res:
            image = image.resize(target_res, resample=3) 

        if generator:
            seed = generator.initial_seed()
        else:
            seed = torch.initial_seed()

        return (image, {'prompt': prompt,
                        'negative_prompt': negative_prompt, 
                        'target_res': target_res, 
                        'num_inference_steps': num_inference_steps,
                        'guidance_scale': guidance_scale,
                        'clip_skip': clip_skip,
                        'seed': seed
                    })