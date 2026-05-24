import math
import torch
import logging
from tqdm import tqdm
from diffusers import StableDiffusionPipeline
from core.upscale_scheduler import UpscaleScheduler
from core.latent_upscaler import UpscalerManager, LatentUpscaler
from core.image_utils import ImageUtils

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
    def match_latent_color(latent_source, latent_target):
        """
        Normalizes latent_target to match the color/brightness range of latent_source.
        Safely handles float16 to prevent exploding latents (NaN/Inf).
        """
        # 1. Save original dtype so we can return it at the end
        orig_dtype = latent_target.dtype
        
        # 2. Cast to float32 to prevent overflow during mean/std calculation!
        source_f32 = latent_source.to(torch.float32)
        target_f32 = latent_target.to(torch.float32)
        
        # 3. Get statistics (in safe 32-bit precision)
        mean_source = source_f32.mean(dim=[2, 3], keepdim=True)
        std_source = source_f32.std(dim=[2, 3], keepdim=True)
        
        mean_target = target_f32.mean(dim=[2, 3], keepdim=True)
        std_target = target_f32.std(dim=[2, 3], keepdim=True)
        
        # 4. Normalize the target latent
        target_normalized = (target_f32 - mean_target) / (std_target + 1e-5)
        
        # 5. Scale and shift
        latent_matched = (target_normalized * std_source) + mean_source
        
        # 6. Cast back to the original dtype (float16)
        return latent_matched.to(orig_dtype)


    @torch.no_grad()
    def generate(
        self, 
        prompt: str, 
        negative_prompt: str,
        target_res: tuple[int, int], 
        num_inference_steps: int,
        guidance_scale: float,
        upscale_factor: float,
        upscale_start_step: int, 
        noise_amount: float,
        seed: int = None,
        clip_skip: int = 0,
        save_intermediates: bool = False
    ):
        import config

        if clip_skip > 1:
            clip_layers = self.pipe.text_encoder.text_model.encoder.layers
            self.pipe.text_encoder.text_model.encoder.layers = clip_layers[:-clip_skip]
        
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
        
        # Setup seed
        if seed:
            torch.manual_seed(seed)

        # Encode Prompts (CFG Setup)
        prompt_embeds, negative_prompt_embeds = self.pipe.encode_prompt(
            prompt, self.device, num_images_per_prompt=1,
            do_classifier_free_guidance=guidance_scale > 1.0,
            negative_prompt=negative_prompt
        )
        encoder_hidden_states = (torch.cat([negative_prompt_embeds, prompt_embeds]) 
                                 if guidance_scale > 1.0 
                                 else prompt_embeds)

        

        # Prepare Initial Base Latents
        self.pipe.scheduler.set_timesteps(device=self.device, timesteps=custom_timesteps)
        # ProgressiveUpscalePipeline.debug_sigmas(self.pipe.scheduler, custom_timesteps)

        latents = self.pipe.prepare_latents(
            1, self.pipe.unet.config.in_channels, init_h, init_w,
            prompt_embeds.dtype, self.device, generator=None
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
                
                # Upscaling
                upscaler = self._get_upscaler(factor=upscale_factor)
                latents = upscaler(latents)

                # Returning UNet scaling
                latents = latents * vae_scale

                # Adding new noise
                noise = torch.randn_like(latents, device=self.device, dtype=self.dtype)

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
                
                with torch.no_grad():
                    noise_pred = self.pipe.unet(latent_model_input, t, encoder_hidden_states=encoder_hidden_states).sample
                    
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                
                latents = self.pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                
                # Move the global counter forward by 1
                global_step_idx += 1
                pbar.update(1)


            image = self.pipe.vae.decode(latents / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
            image = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
            ImageUtils.save(image, config.OUTPUTS_DIR, {'prompt': prompt,
                                                        'negative_prompt': negative_prompt, 
                                                        'target_res': target_res, 
                                                        'num_inference_steps': num_inference_steps,
                                                        'guidance_scale': guidance_scale,
                                                        'upscale_factor': upscale_factor,
                                                        'upscale_start_step': upscale_start_step, 
                                                        'noise_amount': noise_amount,
                                                        'clip_skip': clip_skip,
                                                    })


        pbar.close()

        logging.info("Decoding latents...")
        if torch.isnan(latents).any() or torch.isinf(latents).any():
            logging.error("CRITICAL: Latents exploded!")
            # Find where it exploded
            logging.error(f"Latent stats: Mean {latents.mean()}, Max {latents.max()}, Min {latents.min()}")
        image = self.pipe.vae.decode(latents / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
        image = self.pipe.image_processor.postprocess(image, output_type="pil")[0]
        
        if image.size != target_res:
            image = image.resize(target_res, resample=3) 

        return image
