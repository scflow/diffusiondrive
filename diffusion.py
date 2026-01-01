import torch


class DDPMScheduler:
    def __init__(self, num_timesteps=100, beta_start=1e-4, beta_end=0.02):
        self.num_timesteps = num_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def add_noise(self, original_samples, noise, timesteps):
        device = original_samples.device
        t = timesteps.long().to(device)
        sqrt_alpha_prod = self.sqrt_alphas_cumprod.to(device)[t].view(-1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod.to(device)[t].view(-1, 1, 1)
        return sqrt_alpha_prod * original_samples + sqrt_one_minus * noise


class DDPMSampler:
    def __init__(self, scheduler: DDPMScheduler):
        self.num_timesteps = scheduler.num_timesteps
        self.betas = scheduler.betas
        self.alphas = scheduler.alphas
        self.alphas_cumprod = scheduler.alphas_cumprod
        self.sqrt_one_minus_alphas_cumprod = scheduler.sqrt_one_minus_alphas_cumprod
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas

    def step(self, model_output, timestep, sample):
        device = sample.device
        t = int(timestep)
        alpha_prod_t = self.alphas_cumprod.to(device)[t]
        beta_t = self.betas.to(device)[t]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod.to(device)[t]

        pred_epsilon = (sample - torch.sqrt(alpha_prod_t) * model_output) / sqrt_one_minus
        pred_mean = self.sqrt_recip_alphas.to(device)[t] * (
            sample - beta_t / sqrt_one_minus * pred_epsilon
        )

        if t > 0:
            noise = torch.randn_like(sample)
            variance = self.posterior_variance.to(device)[t]
            pred_sample = pred_mean + torch.sqrt(variance) * noise
        else:
            pred_sample = pred_mean
        return pred_sample
