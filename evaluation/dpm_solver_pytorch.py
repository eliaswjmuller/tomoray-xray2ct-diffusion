"""DPM-Solver++(2M), cut down from https://github.com/LuChengTHU/dpm-solver to what sample_dpm uses:
discrete VP schedule from the training betas, noise-prediction model, multistep order 2, uniform time steps.
"""
import torch


class NoiseScheduleVP:
    """Discrete-time VP schedule on continuous t in [1/N, 1]."""

    def __init__(self, betas):
        log_alphas = 0.5 * torch.log(1 - betas).cumsum(dim=0)
        self.log_alpha_array = self.numerical_clip_alpha(log_alphas).reshape((1, -1,)).to(dtype=torch.float32)
        self.total_N = self.log_alpha_array.shape[1]
        self.t_array = torch.linspace(0., 1., self.total_N + 1)[1:].reshape((1, -1)).to(dtype=torch.float32)

    def numerical_clip_alpha(self, log_alphas, clipped_lambda=-5.1):
        """Clip the log-SNR near t=T (cosine-type schedules are unstable there)."""
        log_sigmas = 0.5 * torch.log(1. - torch.exp(2. * log_alphas))
        lambs = log_alphas - log_sigmas
        idx = torch.searchsorted(torch.flip(lambs, [0]), clipped_lambda)
        if idx > 0:
            log_alphas = log_alphas[:-idx]
        return log_alphas

    def marginal_log_mean_coeff(self, t):
        """log(alpha_t)"""
        return interpolate_fn(t.reshape((-1, 1)), self.t_array.to(t.device), self.log_alpha_array.to(t.device)).reshape((-1))

    def marginal_alpha(self, t):
        return torch.exp(self.marginal_log_mean_coeff(t))

    def marginal_std(self, t):
        """sigma_t"""
        return torch.sqrt(1. - torch.exp(2. * self.marginal_log_mean_coeff(t)))

    def marginal_lambda(self, t):
        """lambda_t = log(alpha_t) - log(sigma_t)"""
        log_mean_coeff = self.marginal_log_mean_coeff(t)
        log_std = 0.5 * torch.log(1. - torch.exp(2. * log_mean_coeff))
        return log_mean_coeff - log_std


class DPM_Solver:
    def __init__(self, model, noise_schedule):
        """model(x, t) predicts the noise; t is on the training scale, [0, 1000 * (N - 1) / N]."""
        self.model = model
        self.noise_schedule = noise_schedule

    def data_prediction_fn(self, x, t):
        """x0 predicted from the noise prediction at continuous time t."""
        ns = self.noise_schedule
        noise = self.model(x, (t.expand((x.shape[0])) - 1. / ns.total_N) * 1000.)
        alpha_t, sigma_t = ns.marginal_alpha(t), ns.marginal_std(t)
        return (x - sigma_t * noise) / alpha_t

    def first_update(self, x, s, t, model_s):
        """First-order step (DDIM) from time s to t."""
        ns = self.noise_schedule
        h = ns.marginal_lambda(t) - ns.marginal_lambda(s)
        sigma_s, sigma_t = ns.marginal_std(s), ns.marginal_std(t)
        alpha_t = ns.marginal_alpha(t)
        phi_1 = torch.expm1(-h)
        return (
            sigma_t / sigma_s * x
            - alpha_t * phi_1 * model_s
        )

    def second_update(self, x, model_prev_list, t_prev_list, t):
        """Second-order multistep step from t_prev_list[-1] to t."""
        ns = self.noise_schedule
        model_prev_1, model_prev_0 = model_prev_list
        t_prev_1, t_prev_0 = t_prev_list
        lambda_prev_1, lambda_prev_0, lambda_t = ns.marginal_lambda(t_prev_1), ns.marginal_lambda(t_prev_0), ns.marginal_lambda(t)
        sigma_prev_0, sigma_t = ns.marginal_std(t_prev_0), ns.marginal_std(t)
        alpha_t = ns.marginal_alpha(t)

        h_0 = lambda_prev_0 - lambda_prev_1
        h = lambda_t - lambda_prev_0
        r0 = h_0 / h
        D1_0 = (1. / r0) * (model_prev_0 - model_prev_1)
        phi_1 = torch.expm1(-h)
        return (
            (sigma_t / sigma_prev_0) * x
            - (alpha_t * phi_1) * model_prev_0
            - 0.5 * (alpha_t * phi_1) * D1_0
        )

    @torch.no_grad()
    def sample(self, x, steps):
        """x at t=1 -> sample at t=1/N in `steps` model evaluations."""
        timesteps = torch.linspace(1., 1. / self.noise_schedule.total_N, steps + 1).to(x.device)
        t_prev_list = [timesteps[0]]
        model_prev_list = [self.data_prediction_fn(x, timesteps[0])]
        x = self.first_update(x, timesteps[0], timesteps[1], model_prev_list[0])
        t_prev_list.append(timesteps[1])
        model_prev_list.append(self.data_prediction_fn(x, timesteps[1]))
        for step in range(2, steps + 1):
            t = timesteps[step]
            if steps < 10 and step == steps:        # lower-order final step
                x = self.first_update(x, t_prev_list[-1], t, model_prev_list[-1])
            else:
                x = self.second_update(x, model_prev_list, t_prev_list, t)
            t_prev_list = [t_prev_list[1], t]
            if step < steps:                        # the last model value is not needed
                model_prev_list = [model_prev_list[1], self.data_prediction_fn(x, t)]
        return x


def interpolate_fn(x, xp, yp):
    """A piecewise linear function y = f(x), using xp and yp as keypoints."""
    N, K = x.shape[0], xp.shape[1]
    all_x = torch.cat([x.unsqueeze(2), xp.unsqueeze(0).repeat((N, 1, 1))], dim=2)
    sorted_all_x, x_indices = torch.sort(all_x, dim=2)
    x_idx = torch.argmin(x_indices, dim=2)
    cand_start_idx = x_idx - 1
    start_idx = torch.where(
        torch.eq(x_idx, 0),
        torch.tensor(1, device=x.device),
        torch.where(
            torch.eq(x_idx, K), torch.tensor(K - 2, device=x.device), cand_start_idx,
        ),
    )
    end_idx = torch.where(torch.eq(start_idx, cand_start_idx), start_idx + 2, start_idx + 1)
    start_x = torch.gather(sorted_all_x, dim=2, index=start_idx.unsqueeze(2)).squeeze(2)
    end_x = torch.gather(sorted_all_x, dim=2, index=end_idx.unsqueeze(2)).squeeze(2)
    start_idx2 = torch.where(
        torch.eq(x_idx, 0),
        torch.tensor(0, device=x.device),
        torch.where(
            torch.eq(x_idx, K), torch.tensor(K - 2, device=x.device), cand_start_idx,
        ),
    )
    y_positions_expanded = yp.unsqueeze(0).expand(N, -1, -1)
    start_y = torch.gather(y_positions_expanded, dim=2, index=start_idx2.unsqueeze(2)).squeeze(2)
    end_y = torch.gather(y_positions_expanded, dim=2, index=(start_idx2 + 1).unsqueeze(2)).squeeze(2)
    cand = start_y + (x - start_x) * (end_y - start_y) / (end_x - start_x)
    return cand
