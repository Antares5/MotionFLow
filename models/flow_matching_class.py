"""
This code is borrowed from https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/gaussian_diffusion.py
"""

import enum
import math

import numpy as np
import torch as th


from abc import ABC, abstractmethod
import torch.distributed as dist

from torchdiffeq import odeint_adjoint as odeint

class FlowMatchingClass:
    """
    Utilities for training and sampling diffusion models.

    Ported directly from here, and then adapted over time to further experimentation.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42

    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    :param loss_type: a LossType determining the loss function to use.
    :param rescale_timesteps: if True, pass floating point timesteps into the
                              model so that they are always scaled like in the
                              original paper (0 to 1000).
    """

    def __init__(
        self,
        *,

        time_steps=50,
    ):

        self.l2_loss = (lambda x, y: (x - y) ** 2)
        self.l1_loss = (lambda x, y: th.abs(x - y))

    def masked_l2(self, x, y, mask):
        loss = self.l2_loss(x, y)
        loss_tensor = loss * mask.float().unsqueeze(-1)
        loss = loss_tensor.sum(dim = list(range(1, len(loss_tensor.shape))))
        n_entries = x.shape[1] * x.shape[2]
        non_zero_elements = mask.sum(dim = list(range(1, len(mask.shape)))) * n_entries
        mse_loss_val = loss / non_zero_elements
        return mse_loss_val
    
    def masked_l1(self, x, y, mask):
        loss = self.l1_loss(x, y)
        loss_tensor = loss * mask.float().unsqueeze(-1)
        loss = loss_tensor.sum(dim = list(range(1, len(loss_tensor.shape))))
        n_entries = x.shape[1] * x.shape[2]
        non_zero_elements = mask.sum(dim = list(range(1, len(mask.shape)))) * n_entries
        mae_loss_val = loss / non_zero_elements
        return mae_loss_val

    def p_sample_loop(
        self,
        model,
        shape,
        noise=None,
        model_kwargs=None,
        device=None,
        progress=False,
        
        ode_kwags=None,
    ):
        """
        Generate samples from the model.

        :param model: the model module.
        :param shape: the shape of the samples, (N, C, H, W).
        :param noise: if specified, the noise from the encoder to sample.
                      Should be of the same shape as `shape`.
        :param clip_denoised: if True, clip x_start predictions to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param device: if specified, the device to create the samples on.
                       If not specified, use a model parameter's device.
        :param progress: if True, show a tqdm progress bar.
        :return: a non-differentiable batch of samples.
        """
        if noise is None:
            noise = th.randn(*shape, device=device)
        
        func = lambda t,x: model(x,
                                 (t.unsqueeze(0).expand(x.shape[0]) if t.dim()==0 else t)
                                    .to(x.device),
                                  **model_kwargs)

        if ode_kwags["method"] in ["euler", "dopri5"]:

            if ode_kwags["method"] == "euler":
                # Euler method
                ode_kwags = dict(
                    rtol = ode_kwags["rtol"],
                    atol = ode_kwags["atol"],
                    method = "euler",
                    options = dict(
                        step_size = ode_kwags["step_size"],)
                )
            elif ode_kwags["method"] == "dopri5":
                # Runge-Kutta method
                ode_kwags = dict(
                    rtol = ode_kwags["rtol"],
                    atol = ode_kwags["atol"],
                    method = "dopri5",
                )
            
            data = odeint(
                func,
                noise,
                th.tensor([0.0, 1.0], device=noise.device, dtype=noise.dtype),
                adjoint_params=(),
                **ode_kwags
            )
            data = data[-1]

        is_return_est = isinstance(data, tuple)
        if is_return_est:
            data, x0_est = data
            assert model.training is not True, "x0_est is only for inference"
        
        if is_return_est:
            data, x0_est
        else:
            return data

    def training_losses(self, model, x_start, t, mask, model_kwargs=None, noise=None, sigma_min=1e-4,):
        """
        Compute training losses for a single timestep.

        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        terms = {}

        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = th.randn_like(x_start)
        assert t is None
        t = th.rand(len(x_start), device=x_start.device, dtype=x_start.dtype)
        t_1d = t[:,]
        t = t[:, None, None]
        x_t = t * x_start + (1 - (1 - sigma_min) * t) * noise
        target = x_start - (1 - sigma_min) * noise

        model_output = model(x_t, t_1d, **model_kwargs)
        terms["rot_l1"] = self.masked_l1(
            target, model_output, mask
        )
        terms["rot_l2"] = self.masked_l2(
            target, model_output, mask
        )
        terms["target"] = target
        terms["pred"] = model_output

        return terms
