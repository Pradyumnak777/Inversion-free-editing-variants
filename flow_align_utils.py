import torch
from tqdm import tqdm
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps

#in flowalign, there is no negative source prompts (like how "" was used in flow-edit)
def calc_v_flowalign(pipe, q_t, p_t, src_embeds, tar_embeds, pooled_src, pooled_tar, omega, t): #should return the velocity using the flowedit method
    '''
    here, q_t is the source path a nd p_t is the target/edit path
    As seen in flow edit, target path is conditioned on oth source and target prompts.
    q_t source is conditioned only on source prompt
    '''
    #batching
    latents = torch.cat([q_t, p_t, p_t])
    prompt_embeds = torch.cat([src_embeds, src_embeds, tar_embeds])
    pooled_embeds = torch.cat([pooled_src, pooled_src, pooled_tar])

    timestep = t.expand(latents.shape[0]) #timesteps for all batches

    #get modfel outputs
    with torch.no_grad():
        v_pred = pipe.transformer(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_embeds,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]

    v_q_src, v_p_base, v_p_cond = v_pred.chunk(3) #source/src prompt, tar/src prompt, tar/tgt prompt

    v_src = v_q_src #no cfg for source 
    v_tar = v_p_base + omega * (v_p_cond - v_p_base) #omega is the regularization term

    return v_src, v_tar


