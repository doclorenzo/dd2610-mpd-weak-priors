"""Planning by optimizing the initial noise of a few-step diffusion sampler (E4, DD2610 group 75).

Our re-implementation, for MPD's trajectory costs, of the weak-prior method of Jia et al., "Weak Diffusion Priors Can
Still Achieve Strong Inverse-Problem Performance" (ICML 2026). No code is copied from their repository (no license).

The prior is the deterministic generator G: x_T -> x_0 given by K DDIM steps with eta = 0, with the same time steps as
MPD's DDIM sampler (so with 0 iterations this planner is the `diffusion_prior` planner with ddim_eta = 0). Instead of
guiding the denoising like MPD, we search over the initial noise:

    min_{x_T}  C(G(x_T; start, goal))   subject to   ||x_T|| = sqrt(d)

where C is MPD's weighted cost (collision, joint limits, velocity, acceleration) of the trajectory with control points
G(x_T), and d = n_learnable_control_points * state_dim. The n samples are optimized independently (C is a sum over
samples and Adam works element-wise). The gradient dC/dx_T is the vector-Jacobian product of MPD's analytic gradient
dC/dx_0 (CostGuideManagerParametricTrajectory) through G, computed with autograd. Before each Adam step the radial
component of the gradient is removed; after it, x_T is projected back onto the sphere of radius sqrt(d), where almost
all the mass of N(0, I) lies, so x_T stays a plausible input for the network.

Jia et al. stop early with a hold-out split of the measurements. Planning has no measurements to hold out, so we keep,
per sample, the iterate with the lowest cost (selection="best") or the last one (selection="last").
"""
import torch

from mpd.models.diffusion_models.diffusion_model_base import make_timesteps
from mpd.models.diffusion_models.sample_functions import apply_hard_conditioning, ddim_create_time_pairs
from torch_robotics.torch_utils.torch_timer import TimerCUDA
from torch_robotics.torch_utils.torch_utils import clip_grad_by_value


def ddim_time_pairs(n_diffusion_steps, n_sampling_steps, skip_type="quadratic"):
    """(t, t_next) of each DDIM step, exactly as in GaussianDiffusionModel.ddim_sample_loop.

    With the quadratic schedule and 100 training steps, K=4 gives t = 90, 40, 10, 1 and K=15 the 15 steps of MPD.
    K=1 degenerates to the single step t=1 (upstream behaviour): use K >= 2.
    """
    pairs = []
    for t, t_next in ddim_create_time_pairs(n_diffusion_steps, n_sampling_steps, skip_type, 0):
        if t == t_next:
            continue
        if t_next < 0:
            t, t_next = 1, 0
        pairs.append((t, t_next))
    return pairs


def ddim_generator(model, x_T, context_emb, hard_conds, time_pairs):
    """Deterministic DDIM (eta = 0) from x_T to x_0, differentiable w.r.t. x_T. Same update as ddim_sample_loop."""
    x = apply_hard_conditioning(x_T.clone(), hard_conds)
    n = x.shape[0]
    for t_cur, t_next in time_pairs:
        t = make_timesteps(n, t_cur, x.device)
        alpha_next = model.alphas_cumprod[t_next]
        eps = model.model(x, t, context_emb)
        x_recon = model.predict_start_from_noise(x, t=t, noise=eps)
        if model.clip_denoised:
            x_recon = x_recon.clamp(-1.0, 1.0)
        x = x_recon * alpha_next.sqrt() + (1.0 - alpha_next).sqrt() * eps
        x = apply_hard_conditioning(x, hard_conds)
    return x


def project_to_sphere(x, radius):
    """Scale each sample (first dimension) to the given norm."""
    norm = x.flatten(1).norm(dim=1).clamp_min(1e-12)
    return x * (radius / norm).view(-1, *([1] * (x.ndim - 1)))


def remove_radial_component(grad, x):
    """Project the gradient of each sample onto the tangent space of the sphere at x."""
    g, xf = grad.flatten(1), x.flatten(1)
    coef = (g * xf).sum(dim=1, keepdim=True) / (xf * xf).sum(dim=1, keepdim=True).clamp_min(1e-12)
    return (g - coef * xf).view_as(grad)


def noise_optimization(
    model,
    cost_guide,
    context_d,
    hard_conds,
    n_samples,
    horizon,
    ddim_sampling_timesteps=4,
    ddim_skip_type="quadratic",
    n_iters=100,
    lr=0.2,
    selection="best",
    clip_grad=True,
    max_grad_value=1.0,
    n_saved_iters=10,
    results_ns=None,
    debug=False,
    **kwargs,
):
    """Optimize n_samples initial noises x_T so that G(x_T) minimizes the planning cost.

    Args:
        model: GaussianDiffusionModel (predict_epsilon=True)
        cost_guide: CostGuideManagerParametricTrajectory; cost_guide(x, return_cost=True) returns the cost of each
            sample and -dC/dx (normalized control points)
        context_d, hard_conds: one context (unbatched), as built by GenerativeOptimizationPlanner.plan_trajectory
        n_iters: Adam steps on x_T
        selection: "best" (lowest-cost iterate of each sample) or "last"
        clip_grad, max_grad_value: clip dC/dx_0 element-wise, as MPD clips its guide gradients
        n_saved_iters: number of intermediate x_0 kept in the returned chain (for plots)

    Returns:
        chain of normalized control points [n_saved + 1, n_samples, horizon, state_dim]; the last entry is the result
    """
    assert model.predict_epsilon, "noise optimization needs an epsilon-prediction model"
    assert selection in ("best", "last"), selection
    device = model.betas.device

    # batch the context and the hard conditions (like GaussianDiffusionModel.run_inference, without mutating them)
    context_b = {k: v.unsqueeze(0).expand(n_samples, *v.shape) for k, v in context_d.items()}
    hard_conds_b = {k: v.unsqueeze(0).expand(n_samples, *v.shape).clone() for k, v in hard_conds.items()}
    with torch.no_grad():
        context_emb = model.context_model(**context_b) if model.context_model is not None else None

    time_pairs = ddim_time_pairs(model.n_diffusion_steps, ddim_sampling_timesteps, ddim_skip_type)
    if debug:
        print(f"noise optimization: DDIM steps {time_pairs}, {n_iters} iterations, lr {lr}")

    shape = (n_samples, horizon, model.state_dim)
    radius = float(horizon * model.state_dim) ** 0.5
    x_T = project_to_sphere(torch.randn(shape, device=device), radius).requires_grad_(True)
    optimizer = torch.optim.Adam([x_T], lr=lr)

    best_cost = torch.full((n_samples,), float("inf"), device=device)
    best_x0 = None
    save_every = max(1, n_iters // max(1, n_saved_iters))
    chain = []
    for it in range(n_iters + 1):
        with TimerCUDA() as t_gen, torch.enable_grad():
            x0 = ddim_generator(model, x_T, context_emb, hard_conds_b, time_pairs)
        with TimerCUDA() as t_cost:
            cost, neg_grad_cost = cost_guide(x0.detach(), return_cost=True)
        x0_detached = x0.detach()

        # keep the lowest-cost iterate of each sample
        if best_x0 is None:
            best_x0 = x0_detached.clone()
            best_cost = cost.detach().clone()
        else:
            improved = cost < best_cost
            best_x0[improved] = x0_detached[improved]
            best_cost[improved] = cost.detach()[improved]
        if it % save_every == 0:
            chain.append(x0_detached.clone())
        if debug and (it % max(1, n_iters // 10) == 0 or it == n_iters):
            print(f"  iter {it:4d}  cost {cost.mean():.4f} (best {best_cost.mean():.4f})")

        t_backward = 0.0
        if it < n_iters:
            grad_x0 = -neg_grad_cost  # dC/dx_0
            if clip_grad:
                grad_x0 = clip_grad_by_value(grad_x0, max_grad_value=max_grad_value)
            with TimerCUDA() as t_bwd:
                optimizer.zero_grad()
                x0.backward(gradient=grad_x0)  # dC/dx_T
                x_T.grad = remove_radial_component(x_T.grad, x_T.detach())
                optimizer.step()
                with torch.no_grad():
                    x_T.copy_(project_to_sphere(x_T, radius))
            t_backward = t_bwd.elapsed

        if results_ns is not None:
            results_ns.t_generator += t_gen.elapsed + t_backward
            results_ns.t_guide += t_cost.elapsed

    result = best_x0 if selection == "best" else x0_detached
    chain.append(result)
    if results_ns is not None:
        results_ns.noise_opt_cost_final = best_cost if selection == "best" else cost.detach()
    return torch.stack(chain)
