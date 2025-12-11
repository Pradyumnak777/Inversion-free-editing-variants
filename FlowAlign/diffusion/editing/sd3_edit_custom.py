## THIS IS THE CODE FORM THE OFFICIAL REPO

# BUT WITH SOME EDITS TO TEST MY CUSTOM IDEA!


from typing import List, Tuple, Optional

import torch
from tqdm import tqdm

from diffusion.base.sd3_sampler import SD3Euler, StableDiffusion3Base

# =======================================================================
# Factory
# =======================================================================

__EDITOR__ = {}

def register_editor(name:str):
    def wrapper(cls):
        if __EDITOR__.get(name, None) is not None:
            raise ValueError(f"Editor {name} already registered.")
        __EDITOR__[name] = cls
        return cls
    return wrapper

def get_editor(name:str, **kwargs):
    if name not in __EDITOR__:
        raise ValueError(f"Editor {name} does not exist.")
    return __EDITOR__[name](**kwargs)

# =======================================================================

@register_editor(name='dual')
class SD3Dual(SD3Euler):
    def sample(self, src_img:torch.Tensor, 
               src_prompt: str, tgt_prompt: str, null_prompt: str,
               NFE:int, img_shape:Optional[Tuple[int]],
               cfg_scale:float=7.0, n_start:int=10, batch_size:int=1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        # encode text prompts
        with torch.no_grad():
            src_prompt_emb = self.prepare_embed(src_prompt, src_prompt_emb) 
            tgt_prompt_emb = self.prepare_embed(tgt_prompt, tgt_prompt_emb)
            null_prompt_emb = self.prepare_embed(null_prompt, null_prompt_emb)

        self.scheduler.set_timesteps(NFE, device=self.transformer.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        with torch.no_grad():
            xt = self.inversion(src_img, [src_prompt, null_prompt],
                                NFE, 
                                cfg_scale=0.0,
                                prompt_emb=src_prompt_emb,
                                null_emb=null_prompt_emb)

        pbar = tqdm(timesteps, total=NFE, desc='SD3 dual')
        for i, t in enumerate(pbar):
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0
            
            with torch.no_grad():
                vxc = self.predict_vector(xt, timestep, tgt_prompt_emb[0], tgt_prompt_emb[1])
                vxn = self.predict_vector(xt, timestep, null_prompt_emb[0], null_prompt_emb[1])
                vx = vxn + cfg_scale * (vxc - vxn)

            xt = xt + (sigma_next-sigma) * vx

        # decode
        with torch.no_grad():
            img = self.decode(xt)
        return img 

@register_editor(name='sdedit')
class SD3SDEdit(SD3Euler):
    def sample(self, src_img:torch.Tensor, 
               src_prompt: str, tgt_prompt: str, null_prompt: str,
               NFE:int, img_shape:Optional[Tuple[int]],
               cfg_scale:float=7.0, n_start:int=10, batch_size:int=1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        # encode text prompts
        with torch.no_grad():
            src_prompt_emb = self.prepare_embed(src_prompt, src_prompt_emb) 
            tgt_prompt_emb = self.prepare_embed(tgt_prompt, tgt_prompt_emb)
            null_prompt_emb = self.prepare_embed(null_prompt, null_prompt_emb)

        self.scheduler.set_timesteps(NFE, device=self.transformer.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        with torch.no_grad():
            zsrc = self.encode(src_img.to(self.vae.device).half())

        pbar = tqdm(timesteps, total=NFE, desc='SD3 SDEdit')
        for i, t in enumerate(pbar):
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0

            if i < NFE - n_start:
                continue
            elif i == NFE-n_start:
                xt = (1-sigma) * zsrc + sigma * torch.randn_like(zsrc)
            
            with torch.no_grad():
                vxc = self.predict_vector(xt, timestep, tgt_prompt_emb[0], tgt_prompt_emb[1])
                vxn = self.predict_vector(xt, timestep, null_prompt_emb[0], null_prompt_emb[1])
                vx = vxn + cfg_scale * (vxc - vxn)

            xt = xt + (sigma_next-sigma) * vx

        # decode
        with torch.no_grad():
            img = self.decode(xt)
        return img 


@register_editor(name='flowedit')
class SD3EulerFE(SD3Euler):
    def sample(self, src_img:torch.Tensor, 
               src_prompt: str, tgt_prompt: str, null_prompt: str,
               NFE:int, img_shape:Optional[Tuple[int]],
               cfg_scale:float=13.5, n_start:int=33, batch_size:int=1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        # encode text prompts
        with torch.no_grad():
            src_prompt_emb = self.prepare_embed(src_prompt, src_prompt_emb) 
            tgt_prompt_emb = self.prepare_embed(tgt_prompt, tgt_prompt_emb)
            null_prompt_emb = self.prepare_embed(null_prompt, null_prompt_emb)

        # initial
        with torch.no_grad():
            zsrc = self.encode(src_img.to(self.vae.device).half())
            zsrc = zsrc.to(self.transformer.device)
        z = zsrc.clone()

        # timesteps (default option. You can make your custom here.)
        self.scheduler.set_timesteps(NFE, device=self.transformer.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        # Solve ODE
        pbar = tqdm(timesteps, total=NFE, desc='SD3 FlowEdit')
        for i, t in enumerate(pbar):

            if i < NFE-n_start:  # skip
                continue

            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0

            noise = torch.randn_like(zsrc)
            ztsrc = (1-sigma) * zsrc + sigma * noise # forward
            zt = z + (ztsrc - zsrc)

            with torch.no_grad():
                # v for current estimate
                pred_v = self.predict_vector(zt, timestep, tgt_prompt_emb[0], tgt_prompt_emb[1])
                pred_vn = self.predict_vector(zt, timestep, null_prompt_emb[0], null_prompt_emb[1])
                pred_v = pred_vn + cfg_scale * (pred_v - pred_vn)
                
                # v for src estimate
                pred_vy = self.predict_vector(ztsrc, timestep, src_prompt_emb[0], src_prompt_emb[1])
                pred_vny = self.predict_vector(ztsrc, timestep, null_prompt_emb[0], null_prompt_emb[1])
                pred_vy = pred_vny + 3.5 * (pred_vy - pred_vny)

                dv = pred_v - pred_vy

            # next step
            z = z + (sigma_next - sigma) * dv

        # decode
        with torch.no_grad():
            img = self.decode(z)
        return img 


'''
Will be modifying this, to test out some hypothesis..
'''
@register_editor(name='flowalign')
class SD3FlowAlign(SD3Euler):
    def sample(self, src_img:torch.Tensor, 
               src_prompt: str, tgt_prompt: str, null_prompt: str,
               NFE:int, img_shape:Optional[Tuple[int]],
               cfg_scale:float=7.0, n_start:int=10, batch_size:int=1,
               src_prompt_emb=None, tgt_prompt_emb=None, null_prompt_emb=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        # encode text prompts
        if tgt_prompt_emb is None:
            with torch.no_grad():
                src_prompt_emb = self.prepare_embed(src_prompt, src_prompt_emb) 
                tgt_prompt_emb = self.prepare_embed(tgt_prompt, tgt_prompt_emb)
                null_prompt_emb = self.prepare_embed(null_prompt, null_prompt_emb)

        self.scheduler.set_timesteps(NFE, device=self.transformer.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        with torch.no_grad():
            zsrc = self.encode(src_img.to(self.vae.device).half())
        xt = zsrc.clone()

        pbar = tqdm(timesteps, total=NFE, desc='SD3 FlowAlign')

        # averaged_prediction_src_clean = None  #introduced for fix-2
        # const = 0.9
        for i, t in enumerate(pbar):
            eps = torch.randn_like(zsrc)
            timestep = t.expand(batch_size)
            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0

            qt = (1-sigma)*zsrc + sigma*eps
            pt = xt + qt - zsrc

            with torch.no_grad():
                vpc = self.predict_vector(pt, timestep, tgt_prompt_emb[0], tgt_prompt_emb[1])
                vpn = self.predict_vector(pt, timestep, src_prompt_emb[0], src_prompt_emb[1])
                vp = vpn + cfg_scale * (vpc - vpn)
                vqn = self.predict_vector(qt, timestep, src_prompt_emb[0], src_prompt_emb[1])
                vq = vqn

                '''
                fix 3- getting difference of latents to see how "srtong" the edit is:
                '''
                if i > 16:

                    current_clean_src = qt - sigma * vq
                    current_clean_tgt = pt - sigma * vp

                    latent_difference = torch.abs(current_clean_src - current_clean_tgt).mean(dim=1, keepdim=True)
                    const = 11 #some constant to scale the power of the new mechanism

                    #so is the latent difference is low, source and target are OK. if its too much,
                    #maybe the edit is too strong or something

                    #so if the difference is too much, we can let it go, making the edit.
                    #if its low, we can hold it more closely..
                    #so e^(-x) can be used...

                    experiment_mask = torch.exp(-latent_difference * const)
                    reg_term = experiment_mask * (current_clean_src - current_clean_tgt)
                
                else:
                    reg_term = qt - sigma*vq - pt + sigma*vp #(src-target)

                '''
                fix 2
                '''
                # if i < 10:
                #     current_clean_src = qt - sigma * vq
                #     current_clean_tgt = pt - sigma * vp

                #     if averaged_prediction_src_clean is None:
                #         averaged_prediction_src_clean = current_clean_src
                #     else:
                #         averaged_prediction_src_clean = const * averaged_prediction_src_clean + (1 - const) * current_clean_src

                #     reg_term = averaged_prediction_src_clean - current_clean_tgt
                
                # else:
                #     reg_term = qt - sigma*vq - pt + sigma*vp #flowalign original..
                '''
                below fix has ffailed/no improvement over flow-align
                '''
                # #trying fix..
                # #the idea is to perform normal ODE reversal (inversion) for a few timesteps
                # #before going back to inversion-free
                # if i < 10: #at the starting 10 steps...
                #     dt = sigma_next - sigma
                #     pt_peek = pt + dt*vp #the target trajectory using euler..
                #     qt_peek = qt + dt * vq #the src trajectory using euler..

                #     t_peek = timesteps[i+1].expand(batch_size) #needed for model output..

                #     #get velocities..for target
                #     vpc_peek = self.predict_vector(pt_peek, t_peek, tgt_prompt_emb[0], tgt_prompt_emb[1]) #no cfg
                #     vpn_peek = self.predict_vector(pt_peek, t_peek, src_prompt_emb[0], src_prompt_emb[1])
                #     vp_peek = vpn_peek + cfg_scale * (vpc_peek - vpn_peek)

                #     #get src velocity
                #     vq_peek = self.predict_vector(qt_peek, t_peek, src_prompt_emb[0], src_prompt_emb[1])

                #     #now, use the formula to get the clean image
                #     pred_clean_src = qt_peek - sigma_next * vq_peek
                #     pred_clean_tgt = pt_peek - sigma_next * vp_peek
                    
                #     #reg term based on euler!!
                #     reg_term = pred_clean_src - pred_clean_tgt

                '''
                original below-
                '''
                # reg_term = qt - sigma*vq - pt + sigma*vp. #(src-target)

            #this 0.01 below is the regularization parameter..
            xt = xt + (sigma_next-sigma) * (vp-vq) + 0.01 * (reg_term)


        # decode
        with torch.no_grad():
            img = self.decode(xt)
        return img 