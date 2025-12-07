# from diffusers import FlowMatchEulerDiscreteScheduler #ts is the flow sampler used in SD3
import torch
from tqdm import tqdm
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps
from FlowEdit_utils import FlowAlignSD3 #using the official functions for absolute match/determinism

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
                 cfg_scale = 10, zeta = 0.01):
        
        #find below my explanation of the paper from a coding POV

        '''
        Flow-Align testing on FLow-Edit data..
        '''

        #encode src_img to latents using VAE
        # x_src = self.encode_image(source_img)


        #ussing official for reproducibility!
        x_edit = FlowAlignSD3(
            pipe=self.pipe,
            scheduler=self.scheduler,
            x_src=x_src,
            src_prompt=source_prompt,
            tar_prompt=target_prompt,
            negative_prompt="",          
            T_steps=num_steps,           
            n_avg=1,                    
            omega=cfg_scale,
            zata=zeta,
            n_min=n_min,
            n_max=n_max,
        )

        # result_image = self.decode_latents(x_edit)
        return x_edit

