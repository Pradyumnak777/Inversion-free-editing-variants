# from diffusers import FlowMatchEulerDiscreteScheduler #ts is the flow sampler used in SD3
import torch
from tqdm import tqdm
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps
from FlowEdit_utils import FlowEditSD3 #using the official functions for absolute match/determinism

class FlowEditSampler():
    def __init__(self, pipe): #pipeline is either SD3 or FLUX
        self.pipe = pipe
        self.scheduler = pipe.scheduler #should be the ODE euler solver
        self.device = pipe.device #put everything where the model is put (might break if vram is less?)

        # if torch.cuda.is_available():
        #     self.device = torch.device("cuda")
        # else:
        #     self.device = pipe.device
        
        # Helper check to ensure correct device usage even with offloading
        if torch.cuda.is_available():
             self.device = torch.device("cuda")
        else:
             self.device = pipe.device

        print(f"Using Scheduler: {self.scheduler.__class__.__name__}") #should be euler


    @torch.no_grad() #frozen
    def __call__(self, x_src, source_prompt, target_prompt, neg_prompt_src = "", neg_prompt_tar = "", num_steps = 50, n_min = 0, n_max = 15,
                 cfg_src = 1.5, cfg_target = 5.5):
        
        #find below my explanation of the paper from a coding POV

        '''
        FlowEdit works on the concept of avoiding inversions.
        The authors WANT to draw a line between the source image and the target edit image.

        BUT, this cant be done as flow/diffusion models are trained to predict the score/vector fields from the
        noisy state and NOT go from one image to another.

        To mitigate this, the anuthors need to first take the images to a noisy state. 

        [ NOTE: here, the time convention is:- noise(1) to image(0) or image(0) to noise(1) ]
        'n_max' is the amount of noise added added to the source image. 
        eg- 15/50 = t_{0.3}. So according to the lerp formula: (1 - 0.3)*img + 0.3*noise  
        we also start the process from 'n_max', and perform the flowedit upto 'n_min'. After n_min,
        we do normal conditioning (without vector subtraction).

        'n_min' is until when we want to "see" the source image. by default, this is 0. So, until we form the target(high structural integrity) 
        
        a target_img path is also considered, whose destination will be the final result. At first, this is at hte source image.
        This will follow the vector field to the 'edit'.
        Steps;
        1. src image is taken back to noise(given by n_max as stated above).

        2. the noisy_target_vector is constructed by: (edit_path + noisy_src_img - src_img). At the start,
        because the edit_path is at the src_img, this is just he noisy_src_img.
        In the later timesteps, this essentially becomes the noise added to the source path, conditioned
        on the source prompt. The edit part is what the euler sampler moves over.

        3. now, the model is fed the noisy_src_img, conditioned on the source prompt.
        Then, it is fed the noisy_target_img, conditioned on the target prompt.

        4. it then predicts the vector fields for both. Because we want to go from src to target, 
        our noise_target_img should move in the direction of the vector field (v_target - v_src)
        SDEdit moves in the direction of v_target, and produces subpar results.

        5. also notice that v_target is conditioned on the same noise added to v_src.
        So hallucination based on different noises is avoided.

        6. finally, step the target_img in the direction of (v_target-v_src), until t < n_max and t > n_min 

        7. repeat for every timestep
        '''

        #encode src_img to latents using VAE
        # x_src = self.encode_image(source_img)


        #ussing official for reproducibility!
        x_edit = FlowEditSD3(
            pipe=self.pipe,
            scheduler=self.scheduler,
            x_src=source_latent,
            src_prompt=source_prompt,
            tar_prompt=target_prompt,
            negative_prompt="",          
            T_steps=num_steps,           
            n_avg=1,                    
            src_guidance_scale=cfg_src,
            tar_guidance_scale=cfg_target,
            n_min=n_min,
            n_max=n_max,
        )

        # result_image = self.decode_latents(x_edit)
        return x_edit


        # #encode the text prompts
        # #initially experimented with unbatched. chose to do it as the original authors for determinism
        # src_prompt_embeds, src_neg_prompt_embeds, src_pooled_embeds, src_neg_pooled_embeds = self.pipe.encode_prompt(
        #     prompt=source_prompt,
        #     prompt_2=None,
        #     prompt_3=None,
        #     negative_prompt=neg_prompt_src,
        #     device=self.device,
        #     do_classifier_free_guidance=True,
        # )
        
        # tar_prompt_embeds, tar_neg_prompt_embeds, tar_pooled_embeds, tar_neg_pooled_embeds = self.pipe.encode_prompt(
        #     prompt=target_prompt,
        #     prompt_2=None,
        #     prompt_3=None,
        #     negative_prompt=neg_prompt_tar,
        #     device=self.device,
        #     do_classifier_free_guidance=True,
        # )
        
        # # Concatenate for batched processing like ts: [src_uncond, src_cond, tar_uncond, tar_cond]
        # # Doign this to FULLY emulate what the authors did, as metrics have to be matched.
        # src_tar_prompt_embeds = torch.cat([
        #     src_neg_prompt_embeds, 
        #     src_prompt_embeds, 
        #     tar_neg_prompt_embeds, 
        #     tar_prompt_embeds
        # ], dim=0)
        
        # src_tar_pooled_embeds = torch.cat([ #All of the prompts for edit/tgt (cuz in sd3 T5 is also used)
        #     src_neg_pooled_embeds,
        #     src_pooled_embeds,
        #     tar_neg_pooled_embeds,
        #     tar_pooled_embeds
        # ], dim=0)

        # #setting the timesteps acc. to n_min, n_max
        # timesteps, T_steps = retrieve_timesteps(
        #     self.scheduler,
        #     num_steps,
        #     self.device,
        #     timesteps=None
        # )
        # self.pipe._num_timesteps = len(timesteps)

        # z_fe = x_src.clone() #this is the edit path. intially, same as src latent

        # #starting the editing process
        # for i,t in tqdm(enumerate(timesteps), total=len(timesteps)):
        #     remaining_steps = T_steps - i
        #     if remaining_steps > n_max:
        #         continue #wait till we reach desired noise level


        #     t_i = t / 1000.0
        #     if i + 1 < len(timesteps):
        #         t_i_minus_1 = timesteps[i + 1] / 1000.0
        #     else:
        #         t_i_minus_1 = torch.zeros_like(t_i).to(t_i.device)


        #     if remaining_steps > n_min: #at n_min, we stop using this vector field to guide edit path, and use just v_target
        #         # Flowedit part (batching, to match official repo)
        #         noise = torch.randn_like(x_src).to(self.device)
                
        #         # Using linear t_curr for mixing matches the official code
        #         z_src_noisy = (1 - t_i) * x_src + t_i * noise
        #         z_tar_noisy = z_fe + (z_src_noisy - x_src)
                
        #         batched_latents = torch.cat([z_src_noisy, z_src_noisy, z_tar_noisy, z_tar_noisy])
                
        #         # get 2 model outputs at once
        #         # v_src, v_tar = self.get_model_output_batched(
        #         #     batched_latents, 
        #         #     t, 
        #         #     src_tar_prompt_embeds, 
        #         #     src_tar_pooled_embeds,
        #         #     cfg_src,
        #         #     cfg_target
        #         # )

        #         #using the official computation to be safe..
        #         v_src, v_tar = calc_v_sd3(
        #         self.pipe,
        #         batched_latents,
        #         src_tar_prompt_embeds=src_tar_prompt_embeds,
        #         src_tar_pooled_prompt_embeds=src_tar_pooled_embeds,
        #         src_guidance_scale=cfg_src,
        #         tar_guidance_scale=cfg_target,
        #         t=t,
        #     )
                
        #         v_direction = v_tar - v_src
                
        #         dt = t_i_minus_1 - t_i #delta time
        #         #update the edit path
        #         z_fe = z_fe.to(torch.float32)
        #         z_fe = z_fe + dt * v_direction
        #         z_fe = z_fe.to(v_direction.dtype)
            
        #     else:
        #         #do normal (SDEdit phase)
        #         if remaining_steps == n_min:
        #             noise = torch.randn_like(x_src).to(self.device)
        #             # For the switch, Official code uses scale_noise (which uses sigma)
        #             # We replicate that logic here
        #             x_src_normal = scale_noise(self.scheduler, x_src, t, noise=noise)
        #             xt_tar = z_fe + x_src_normal - x_src
                
        #         batched_latents = torch.cat([xt_tar, xt_tar, xt_tar, xt_tar])
                
        #         _, v_tar = calc_v_sd3(
        #             self.pipe,
        #             batched_latents,
        #             src_tar_prompt_embeds=src_tar_prompt_embeds,
        #             src_tar_pooled_prompt_embeds=src_tar_pooled_embeds,
        #             src_guidance_scale=cfg_src,
        #             tar_guidance_scale=cfg_target,
        #             t=t,
        #         )

        #         # z_fe = z_fe.to(torch.float32)
        #         # z_fe = z_fe + dt * v_tar
        #         # z_fe = z_fe.to(v_tar.dtype). #this could be causing issues with replication..

        #         xt_tar = xt_tar.to(torch.float32)
        #         prev_sample = xt_tar + (t_i_minus_1 - t_i) * v_tar
        #         prev_sample = prev_sample.to(v_tar.dtype)
        #         xt_tar = prev_sample

        # x_out = z_fe if n_min == 0 else xt_tar
        # output = self.decode_latents(x_out)
        # return output #decode the edited latent after all these steps


    #HELPER funcs!

    def encode_image(self, image):
        dtype = self.pipe.vae.dtype
        vae_device = self.pipe.vae.device

        # FIX: previously i didnt add ts, couldve been affecting the slightly off metric reproduction..
        # Was there in the official repo..
        image = image.convert("RGB")
        image = image.crop(
            (
                0, 
                0,
                image.width - image.width % 16,
                image.height - image.height % 16,
            )
        )

        # image encoding using sd3 VAE
        # Send input to where the VAE is (CPU or GPU)
        image = self.pipe.image_processor.preprocess(image).to(vae_device, dtype=dtype)

        if hasattr(self.pipe.vae, "disable_slicing"):
            self.pipe.vae.disable_slicing()
        
        with torch.autocast("cuda"):
            posterior = self.pipe.vae.encode(image).latent_dist #mean and variance
            latents = posterior.mode()

        shift_factor = getattr(self.pipe.vae.config, "shift_factor", 0.0)
        scaling_factor = getattr(self.pipe.vae.config, "scaling_factor", 1.5305)

        # APPLY SHIFT THEN SCALE!! (if u dont do ts it wont replicate!!)
        latents = (latents - shift_factor) * scaling_factor

        return latents.to(device=self.device, dtype=self.pipe.transformer.dtype)
    
    def decode_latents(self, latents):
        # Move latents to VAE device
        vae_device = self.pipe.vae.device
        latents = latents.to(vae_device)

        shift_factor = getattr(self.pipe.vae.config, "shift_factor", 0.0)
        scaling_factor = getattr(self.pipe.vae.config, "scaling_factor", 1.5305)

        #do unscaling (we did this during encoding) and shifting
        latents = (latents / scaling_factor) + shift_factor

        latents = latents.to(self.pipe.vae.device, dtype=self.pipe.vae.dtype)

        with torch.autocast("cuda"):
            image_tensor = self.pipe.vae.decode(latents, return_dict=False)[0] #tuple is returned
        
        image = self.pipe.image_processor.postprocess(image_tensor, output_type="pil")[0]
        return image

    # def get_model_output_batched(self, batched_latents, t, prompt_embeds, pooled_embeds, 
    #                               cfg_src, cfg_tar):
    #     # Ensure transformer is on GPU
    #     if hasattr(self.pipe.transformer, "device") and self.pipe.transformer.device.type != "cuda":
    #          self.pipe.transformer.to(self.device)

    #     t_input = t.expand(batched_latents.shape[0])
        
    #     with torch.no_grad():
    #         vf_pred = self.pipe.transformer(
    #             hidden_states=batched_latents,
    #             timestep=t_input,
    #             encoder_hidden_states=prompt_embeds,
    #             pooled_projections=pooled_embeds,
    #             return_dict=False
    #         )[0]
        
    #     # Chunk into 4 parts
    #     src_uncond, src_cond, tar_uncond, tar_cond = vf_pred.chunk(4)
        
    #     # Apply CFG separately for source and target
    #     v_src = src_uncond + cfg_src * (src_cond - src_uncond)
    #     v_tar = tar_uncond + cfg_tar * (tar_cond - tar_uncond)
        
    #     return v_src, v_tar