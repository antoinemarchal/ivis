import os
import time
import numpy as np
import torch
from scipy.optimize import fmin_l_bfgs_b

from ivis.logger import logger
from ivis.utils import dutils


def optimize_scipy_lbfgsb(*, model, x0, bounds64, param_shape, max_its,
                          cost_dev, optim_dev, params):
    if optim_dev.type == "cuda":
        logger.info("positivity=True with optim_device on CUDA → falling back to CPU for SciPy L-BFGS-B.")

    def fun_and_grad(x):
        f, g = model.loss(x, shape=param_shape, device=cost_dev, jac=True, **params)
        return float(f), np.ascontiguousarray(g, dtype=np.float64)

    logger.info(f"Starting optimisation: SciPy L-BFGS-B (CPU optimizer), cost on {cost_dev}")
    x_opt, f_opt, info = fmin_l_bfgs_b(
        fun_and_grad, x0, bounds=bounds64,
        m=7, pgtol=1e-8, factr=1e7, maxls=20,
        maxiter=int(max_its), iprint=-1,
    )
    return x_opt.reshape(param_shape)


def optimize_torch_lbfgs(*, model, x_init, dtype, history_size, max_its,
                         cost_dev, optim_dev, params):
    for dev in [cost_dev, optim_dev]:
        if dev.type == "cuda":
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            torch.cuda.reset_peak_memory_stats(idx)

    logger.info(
        f"Starting optimisation: PyTorch LBFGS on {optim_dev} (unconstrained); "
        f"cost on {cost_dev}"
    )

    x_param = torch.tensor(x_init, dtype=dtype, device=optim_dev, requires_grad=True)

    opt = torch.optim.LBFGS(
        [x_param],
        lr=1.0,
        max_iter=int(max_its),
        history_size=history_size,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=0.0,
    )

    def _mem_info() -> str:
        mem_bits = []
        if cost_dev.type == "cuda":
            torch.cuda.synchronize(cost_dev)
            mem_bits.append(dutils.gpu_mem_str(cost_dev))
        if optim_dev.type == "cuda" and (optim_dev.index != cost_dev.index):
            torch.cuda.synchronize(optim_dev)
            mem_bits.append(dutils.gpu_mem_str(optim_dev))
        return " | ".join(mem_bits)

    iter_k = {"k": 0}  # counts closure calls (true expensive evals)

    def closure():
        iter_k["k"] += 1
        opt.zero_grad(set_to_none=True)

        if cost_dev == optim_dev:
            loss = model.objective(x_param, device=cost_dev, **params)
            if x_param.grad is None:
                raise RuntimeError("objective() did not produce gradients on x_param.")
            mem_info = _mem_info()
        else:
            x_for_cost = x_param.detach().to(cost_dev).requires_grad_(True)
            loss = model.objective(x_for_cost, device=cost_dev, **params)
            if x_for_cost.grad is None:
                raise RuntimeError("objective() did not produce gradients on x_for_cost.")
            mem_info = _mem_info()
            x_param.grad = x_for_cost.grad.to(optim_dev)
            del x_for_cost

        logger.info(
            f"[PID {os.getpid()}] [Iter {iter_k['k']}/{max_its}] "
            f"Iter cost: {float(loss.detach().cpu()):.6e} "
            f"(optim_dev={optim_dev}, cost_dev={cost_dev})"
            + (f" | {mem_info}" if mem_info else "")
        )
        return loss

    if cost_dev.type == "cuda":
        torch.cuda.synchronize(cost_dev)
    t0 = time.perf_counter()
    final_loss = opt.step(closure)
    if cost_dev.type == "cuda":
        torch.cuda.synchronize(cost_dev)
    elapsed = time.perf_counter() - t0

    if optim_dev == cost_dev:
        end_mem_info = dutils.gpu_mem_str(cost_dev) if cost_dev.type == "cuda" else ""
    else:
        end_mem_info = " | ".join(
            [dutils.gpu_mem_str(d) for d in (cost_dev, optim_dev) if d.type == "cuda"]
        )

    logger.info(
        f"[Timing] LBFGS (optim_dev={optim_dev}, cost_dev={cost_dev}) "
        f"took {elapsed:.2f} s; final loss={float(final_loss):.6g}; "
        f"closure_calls={iter_k['k']}"
        + (f" | {end_mem_info}" if end_mem_info else "")
    )

    return x_param.detach().cpu().numpy()


def optimize_torch_cg(*, model, x_init, dtype, max_its, cost_dev, optim_dev, params,
                      tol=1e-6, atol=0.0):
    if not hasattr(model, "apply_normal_operator") or not hasattr(model, "quadratic_rhs"):
        raise TypeError("CG solver requires model.apply_normal_operator() and model.quadratic_rhs().")

    if optim_dev != cost_dev:
        logger.info(f"CG uses the cost device for operator applications; solving on {cost_dev}.")

    logger.info(f"Starting optimisation: Conjugate Gradient on {cost_dev}")

    x = torch.tensor(x_init, dtype=dtype, device=cost_dev)
    rhs = model.quadratic_rhs(x_shape=tuple(x.shape), device=cost_dev, **params).to(dtype)

    def apply_a(v):
        return model.apply_normal_operator(v, device=cost_dev, **params).to(dtype)

    if cost_dev.type == "cuda":
        torch.cuda.synchronize(cost_dev)
    t0 = time.perf_counter()

    r = rhs - apply_a(x)
    p = r.clone()
    rr = torch.sum(r * r)
    rhs_norm = torch.linalg.vector_norm(rhs).item()
    threshold = max(float(atol), float(tol) * rhs_norm)

    iter_count = 0
    for k in range(1, int(max_its) + 1):
        Ap = apply_a(p)
        denom = torch.sum(p * Ap)
        denom_value = float(denom.detach().cpu())
        if abs(denom_value) < 1e-30:
            logger.warning(f"[CG] Breakdown at iter {k}: p^T A p is too small ({denom_value:.3e}).")
            iter_count = k - 1
            break

        alpha = rr / denom
        x = x + alpha * p
        r = r - alpha * Ap

        res_norm = torch.linalg.vector_norm(r).item()
        logger.info(
            f"[PID {os.getpid()}] [CG Iter {k}/{max_its}] residual={res_norm:.6e}"
        )
        iter_count = k
        if res_norm <= threshold:
            break

        rr_new = torch.sum(r * r)
        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new

    final_loss = float(model.objective(x, device=cost_dev, **params).detach().cpu())
    if cost_dev.type == "cuda":
        torch.cuda.synchronize(cost_dev)
    elapsed = time.perf_counter() - t0

    end_mem_info = dutils.gpu_mem_str(cost_dev) if cost_dev.type == "cuda" else ""
    logger.info(
        f"[Timing] CG (cost_dev={cost_dev}) took {elapsed:.2f} s; "
        f"final loss={final_loss:.6g}; iterations={iter_count}"
        + (f" | {end_mem_info}" if end_mem_info else "")
    )

    return x.detach().cpu().numpy()


def _quadratic_extrapolation(loss, gradient, previous_gradient, displacement, momentum):
    """Cost and gradient at x + momentum * displacement for a fixed quadratic.

    ``displacement`` is x - previous_x. Accumulate scalar products in double
    precision in chunks to avoid full-size double image temporaries on CUDA.
    The returned gradient has its own storage whenever momentum is nonzero.
    """
    if momentum == 0.0:
        return loss, gradient
    gradient_delta = gradient - previous_gradient
    slope = torch.zeros((), dtype=torch.float64, device=gradient.device)
    curvature = torch.zeros_like(slope)
    chunks = zip(displacement.reshape(-1).split(1 << 20),
                 gradient.reshape(-1).split(1 << 20),
                 gradient_delta.reshape(-1).split(1 << 20))
    for delta, grad, grad_delta in chunks:
        delta64 = delta.double()
        slope.add_(torch.dot(delta64, grad.double()))
        curvature.add_(torch.dot(delta64, grad_delta.double()))
    extrapolated_loss = loss + momentum * slope + 0.5 * momentum**2 * curvature
    extrapolated_gradient = gradient_delta.mul_(momentum).add_(gradient)
    return extrapolated_loss, extrapolated_gradient


def _lower_bound_projection(positivity, positivity_floor, shape, dtype, device):
    """Return the projection applied to FISTA iterates, or None when there is no bound.

    positivity_floor=None keeps the original ``clamp(min=0)``. Otherwise the lower bound is
    the (scalar or broadcastable array) floor, which must be finite and <= 0: a soft
    positivity that lets the solution go as low as -c*sigma, so that noise stays two-sided
    while strongly negative sidelobes are still removed.
    """
    if not positivity:
        if positivity_floor is not None:
            raise ValueError("positivity_floor requires positivity=True.")
        return None
    if positivity_floor is None:
        return lambda v: v.clamp_min(0)
    floor = torch.as_tensor(np.asarray(positivity_floor), dtype=dtype, device=device)
    if not bool(torch.isfinite(floor).all()):
        raise ValueError("positivity_floor must be finite.")
    if bool((floor > 0).any()):
        raise ValueError("positivity_floor must be <= 0 (a negative lower bound, e.g. -4 sigma).")
    try:
        broadcast = torch.broadcast_shapes(tuple(floor.shape), tuple(shape))
    except RuntimeError:
        broadcast = None
    if broadcast != tuple(shape):
        raise ValueError(f"positivity_floor of shape {tuple(floor.shape)} does not broadcast to the image shape {tuple(shape)}.")
    if floor.ndim == 0:
        value = float(floor)
        return lambda v: v.clamp_min(value)
    return lambda v: torch.maximum(v, floor)


@torch.no_grad()
def _estimate_lipschitz_power(*, model, x_shape, dtype, cost_dev, params, power_iters=30, seed=0, rtol=1.0e-3):
    """Largest eigenvalue L of the full Hessian by power iteration from a FIXED pseudo-random start vector (seeded CPU generator: the estimate does not
    depend on the device or on the run). One Hessian-vector product per iteration; the Rayleigh quotient of the unit vector is accumulated in double
    precision. It stops when the quotient changes by less than ``rtol`` (after 5 iterations) or after ``power_iters``. Power iteration approaches the
    eigenvalue from below, so a step f / L needs f < 1 as a margin.

    The Hessian-vector product is ``model.apply_normal_operator`` when the model has it (the gram model: Gram operator, single-dish and spatial terms),
    otherwise ``grad(v) - grad(0)``, which is exact for a fixed quadratic objective (``supports_quadratic_gradient_reuse``).
    Returns (L, iterations, last relative change)."""
    if hasattr(model, "apply_normal_operator"):
        hessian_vector = lambda vec: model.apply_normal_operator(vec, device=cost_dev, **params).to(dtype)
    elif getattr(model, "supports_quadratic_gradient_reuse", False):
        def gradient(vec):
            with torch.enable_grad():
                leaf = vec.detach().clone().requires_grad_(True)
                model.objective(leaf, device=cost_dev, **params)
            if leaf.grad is None:
                raise RuntimeError("objective() did not produce a gradient.")
            return leaf.grad.detach()
        gradient_at_zero = gradient(torch.zeros(tuple(x_shape), dtype=dtype, device=cost_dev))
        hessian_vector = lambda vec: (gradient(vec) - gradient_at_zero).to(dtype)
    else:
        raise TypeError("step_mode='fixed' needs model.apply_normal_operator() or a fixed quadratic objective "
                        "(supports_quadratic_gradient_reuse) to estimate the Lipschitz constant; or give fixed_step.")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    v = torch.randn(tuple(x_shape), generator=generator, dtype=torch.float32).to(device=cost_dev, dtype=dtype)
    v = v / torch.linalg.vector_norm(v)
    previous, change, lam = None, float("inf"), 0.0
    for iteration in range(1, max(5, int(power_iters)) + 1):
        Av = hessian_vector(v)
        lam = float(torch.dot(v.reshape(-1).double(), Av.reshape(-1).double()))
        norm = float(torch.linalg.vector_norm(Av))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("the Hessian-vector product is zero or non-finite: cannot estimate the Lipschitz constant.")
        v = Av / norm
        if previous is not None:
            change = abs(lam - previous) / max(abs(lam), 1.0e-300)
            if iteration >= 5 and change <= rtol:
                break
        previous = lam
    if not lam > 0.0:
        raise ValueError(f"non-positive Rayleigh quotient {lam:.3e}: the Hessian must be positive semi-definite.")
    return lam, iteration, change


def optimize_torch_fista(
    *, model, x_init, dtype, max_its, cost_dev, optim_dev, params,
    positivity=False, initial_step=None, initial_update=1.0e-5,
    backtracking_factor=0.5, grow_factor=1.25, loss_only_line_search=False,
    quadratic_gradient_reuse=None, positivity_floor=None,
    positivity_floor_warmup_iterations=None,
    step_mode="adaptive", step_factor=0.85, fixed_step=None, line_search_tolerance=0.05,
    lipschitz_power_iters=30, lipschitz_seed=0,
):
    """FISTA (monotone backtracking by default; constant step with step_mode='fixed') using gradients from ``model.objective``.

    ``loss_only_line_search`` avoids computing a gradient for each trial
    point.  It is available only to models that opt in with
    ``supports_loss_only_objective = True`` and honour
    ``compute_grad=False`` in ``objective``.

    ``quadratic_gradient_reuse=None`` (default) enables reuse for models
    declaring ``supports_quadratic_gradient_reuse = True``. Such models must
    have a fixed quadratic objective throughout the solve. Costs and gradients
    at extrapolated points are obtained from accepted iterates; every candidate
    is evaluated with its gradient for use by the next iteration. This takes
    precedence over ``loss_only_line_search``. Set reuse to False for the
    original evaluation sequence, or True to require a compatible model.
    Borderline comparisons refresh the extrapolated point directly to avoid
    roundoff in the quadratic identities stalling a nearly converged solve.

    ``positivity_floor`` (default None: iterates are clamped at 0) replaces the lower
    bound of the positivity projection by a negative scalar or per-pixel array, e.g.
    -4 sigma(x, y). It requires ``positivity=True``.

    ``positivity_floor_warmup_iterations`` (default None: no schedule) runs the first N iterations with plain positivity (lower bound 0)
    and the remaining ones with ``positivity_floor``; with ``positivity_floor=None`` the bound is removed after the N iterations (the
    solution is unconstrained at the end). Plain positivity early suppresses the faint large-scale sidelobes, relaxing the bound in the
    last iterations lets the noise become two-sided again and keeps deep negative features such as absorption, which a floor of -c*sigma
    would clip. It needs 1 <= N < max_its; the momentum is not reset at the switch.

    ``step_mode`` selects the step rule:

    * ``"adaptive"`` (default of this function): the backtracking/growing step described above. A trial step is accepted when
      ``loss_candidate <= majorizer + line_search_tolerance * eps * scale`` (scale = the larger of the two magnitudes, eps the working precision). In the late
      iterations that comparison is between numbers equal to round-off, so with a tolerance of 0 the accept/halve decision, and with it the step history and the noise
      level the channel ends with, can differ between runs on identical data; a small tolerance (default 0.05, about 50 times the round-off noise of the margin and far
      below its usual spacing) makes the decision reproducible and leaves the path unchanged otherwise. 0 gives the previous behaviour.
    * ``"fixed"``: ONE constant step for the whole solve, ``fixed_step`` if given, else ``step_factor / L`` with L the largest eigenvalue of the full Hessian by a
      deterministic power iteration (``lipschitz_power_iters``, ``lipschitz_seed``). There is no accept test, no halving and no growth, so the result depends smoothly
      on the data (a small change of the visibilities gives a small change of the image) and identical runs agree. The momentum restart is kept without touching the step;
      a repeated restart that is not round-off raises an error (the step is too large). ``step_factor`` (default 0.85) must stay below 1. A constant step gives a
      different, equally valid early-stopped solution than the adaptive one (same objective; the noise level is 1-8% higher at the same iterations).
    """
    if step_mode not in ("adaptive", "fixed"):
        raise ValueError("step_mode must be 'adaptive' or 'fixed'.")
    fixed = step_mode == "fixed"
    if not np.isfinite(line_search_tolerance) or line_search_tolerance < 0.0:
        raise ValueError("line_search_tolerance must be finite and >= 0.")
    if fixed and fixed_step is None and not (np.isfinite(step_factor) and step_factor > 0.0):
        raise ValueError("step_factor must be finite and positive.")
    if fixed and fixed_step is not None and not (np.isfinite(fixed_step) and fixed_step > 0.0):
        raise ValueError("fixed_step must be finite and positive.")
    if int(lipschitz_power_iters) < 1:
        raise ValueError("lipschitz_power_iters must be at least one.")
    if max_its < 1:
        raise ValueError("max_its must be at least one.")
    if not 0.0 < backtracking_factor < 1.0:
        raise ValueError("backtracking_factor must lie between zero and one.")
    if grow_factor < 1.0:
        raise ValueError("grow_factor must be at least one.")
    if initial_update <= 0.0:
        raise ValueError("initial_update must be positive.")
    if positivity_floor_warmup_iterations is not None and not 1 <= int(positivity_floor_warmup_iterations) < int(max_its):
        raise ValueError("positivity_floor_warmup_iterations must lie between 1 and max_its - 1.")
    supports_reuse = getattr(model, "supports_quadratic_gradient_reuse", False)
    if quadratic_gradient_reuse is None:
        quadratic_gradient_reuse = supports_reuse
    elif quadratic_gradient_reuse and not supports_reuse:
        raise ValueError(
            "quadratic_gradient_reuse=True requires a model declaring "
            "supports_quadratic_gradient_reuse=True (a fixed quadratic objective)."
        )
    if (loss_only_line_search and not quadratic_gradient_reuse
            and not getattr(model, "supports_loss_only_objective", False)):
        raise ValueError(
            "loss_only_line_search=True requires a model that supports "
            "objective(..., compute_grad=False)."
        )

    if optim_dev != cost_dev:
        logger.info(f"FISTA uses the cost device for objective evaluations; solving on {cost_dev}.")

    x = torch.as_tensor(x_init, dtype=dtype, device=cost_dev).clone()
    warmup = positivity_floor_warmup_iterations is not None
    if warmup and not positivity:
        raise ValueError("positivity_floor_warmup_iterations requires positivity=True.")
    project = _lower_bound_projection(positivity, None if warmup else positivity_floor, x.shape, dtype, cost_dev)       # warm-up: plain positivity
    project_final = None                                              # after the warm-up: the floor, or no bound at all when there is no floor
    if warmup and positivity_floor is not None:
        project_final = _lower_bound_projection(positivity, positivity_floor, x.shape, dtype, cost_dev)
    if project is not None:
        x.copy_(project(x))
    y = x.clone()
    t_k = 1.0
    objective_evaluations = 0
    quadratic_refreshes = 0
    extrapolated_evaluation = False
    # Gram arithmetic can have lower precision than the solver image.
    reuse_eps = max(torch.finfo(dtype).eps,
                    torch.finfo(getattr(model, "gram_dtype", dtype)).eps)

    def evaluate(candidate, *, compute_grad=True):
        nonlocal objective_evaluations
        objective_evaluations += 1
        leaf = candidate.detach().requires_grad_(compute_grad)
        if compute_grad:
            loss = model.objective(leaf, device=cost_dev, **params)
            if leaf.grad is None:
                raise RuntimeError("objective() did not produce a gradient.")
            return loss.detach(), leaf.grad.detach()

        # The model opts in above.  ``no_grad`` is essential: simply skipping
        # ``backward`` would still retain a full candidate graph.
        with torch.no_grad():
            loss = model.objective(
                leaf, device=cost_dev, compute_grad=False, **params
            )
        return loss.detach(), None

    def near_roundoff(left, right):
        scale = torch.maximum(left.abs(), right.abs()).clamp_min(torch.finfo(dtype).tiny)
        return torch.abs(left - right) <= 8 * reuse_eps * scale

    def evaluate_trial(reference, reference_loss, reference_gradient, step):
        candidate = reference - step * reference_gradient
        if project is not None:
            candidate = project(candidate)
        loss, gradient = evaluate(
            candidate, compute_grad=quadratic_gradient_reuse or not loss_only_line_search
        )
        delta = candidate - reference
        majorizer = (reference_loss + torch.sum(reference_gradient * delta)
                     + torch.sum(delta * delta) / (2.0 * step))
        return candidate, loss, gradient, majorizer

    loss_x, grad_x = evaluate(x)
    if quadratic_gradient_reuse:
        loss_y, grad_y = loss_x, grad_x
    if initial_step is None:
        initial_step = initial_update / max(float(grad_x.abs().max()), 1.0e-20)
    step = float(initial_step)
    if fixed:
        if fixed_step is not None:
            step = float(fixed_step)
            logger.info(f"[FISTA-FIXED] constant step given: {step:.6e}")
        else:
            t_power = time.perf_counter()
            lipschitz, power_its, power_change = _estimate_lipschitz_power(
                model=model, x_shape=tuple(x.shape), dtype=dtype, cost_dev=cost_dev, params=params,
                power_iters=lipschitz_power_iters, seed=lipschitz_seed)
            if cost_dev.type == "cuda":
                torch.cuda.synchronize(cost_dev)
            step = float(step_factor) / lipschitz
            logger.info(f"[FISTA-FIXED] constant step {step:.6e} = {float(step_factor):.4g} / L; L={lipschitz:.6e} after {power_its} power iterations "
                        f"(last relative change {power_change:.2e}) in {time.perf_counter() - t_power:.1f} s")
    logger.info(
        f"Starting optimisation: FISTA on {cost_dev}"
        + (" with positivity projection" if positivity else "")
        + (f"; constant step={step:.6e}" if fixed else f"; initial step={step:.6e}; line-search tolerance={float(line_search_tolerance):g}")
        + f"; quadratic gradient reuse={quadratic_gradient_reuse}"
    )

    if cost_dev.type == "cuda":
        torch.cuda.synchronize(cost_dev)
    t0 = time.perf_counter()

    restart_streak = 0
    for iteration in range(1, int(max_its) + 1):
        if warmup and iteration == int(positivity_floor_warmup_iterations) + 1:
            project = project_final                       # read by evaluate_trial at call time
            logger.info(f"[FISTA Iter {iteration}/{max_its}] lower bound: plain positivity replaced by "
                        + ("positivity_floor" if project is not None else "no bound"))
        if not quadratic_gradient_reuse:
            loss_y, grad_y = evaluate(y)
        elif extrapolated_evaluation and near_roundoff(loss_y, loss_x):
            loss_y, grad_y = evaluate(y)
            extrapolated_evaluation = False
            quadratic_refreshes += 1
        reference_y, local_t = y, t_k
        if loss_y > loss_x:
            # In loss-only mode an accepted candidate deliberately has no
            # cached gradient.  A monotone restart is rare, but when it
            # occurs obtain the gradient at x before using it as the new
            # reference point.
            if grad_x is None:
                _loss_x_check, grad_x = evaluate(x)
            reference_y, loss_y, grad_y, local_t = x, loss_x, grad_x, 1.0
            extrapolated_evaluation = False

        accepted = False
        for _ in range(1 if fixed else 30):
            candidate, loss_candidate, grad_candidate, majorizer = evaluate_trial(
                reference_y, loss_y, grad_y, step
            )
            if extrapolated_evaluation and near_roundoff(loss_candidate, majorizer):
                loss_y, grad_y = evaluate(reference_y)
                extrapolated_evaluation = False
                quadratic_refreshes += 1
                if loss_y > loss_x:
                    reference_y, loss_y, grad_y, local_t = x, loss_x, grad_x, 1.0
                # Rebuild the trial with the refreshed gradient at the same
                # step size; a refresh does not consume a backtracking step.
                candidate, loss_candidate, grad_candidate, majorizer = evaluate_trial(
                    reference_y, loss_y, grad_y, step
                )
            if fixed:
                ok = bool(torch.isfinite(loss_candidate))
            elif line_search_tolerance > 0.0:
                scale = torch.maximum(loss_candidate.abs(), majorizer.abs()).clamp_min(torch.finfo(dtype).tiny)
                ok = bool(torch.isfinite(loss_candidate) and loss_candidate <= majorizer + line_search_tolerance * reuse_eps * scale)
            else:
                ok = bool(torch.isfinite(loss_candidate) and loss_candidate <= majorizer)
            if ok:
                accepted = True
                break
            step *= backtracking_factor

        if not accepted:
            raise RuntimeError("FISTA failed to find a finite descent step." if not fixed
                               else f"FISTA with the constant step {step:.6e} produced a non-finite loss: the step is too large.")
        if loss_candidate > loss_x:
            restart_streak += 1
            if fixed and restart_streak >= 2 and not near_roundoff(loss_candidate, loss_x):      # at convergence the loss stalls at round-off: not an error
                raise RuntimeError(f"FISTA constant step {step:.6e} is too large: a plain gradient step from the current iterate "
                                   f"increases the loss (iteration {iteration}); lower step_factor.")
            y, t_k, step = x.clone(), 1.0, (step if fixed else step * backtracking_factor)
            if quadratic_gradient_reuse:
                loss_y, grad_y = loss_x, grad_x
                extrapolated_evaluation = False
            logger.info(f"[FISTA Iter {iteration}/{max_its}] restart; loss={float(loss_x):.6e}; step={step:.6e}")
            continue

        restart_streak = 0
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * local_t * local_t))
        momentum = (local_t - 1.0) / t_next
        displacement = candidate - x
        y = candidate + momentum * displacement
        if quadratic_gradient_reuse:
            loss_y, grad_y = _quadratic_extrapolation(
                loss_candidate, grad_candidate, grad_x, displacement, momentum
            )
            extrapolated_evaluation = momentum != 0.0
        del displacement
        rel_change = torch.linalg.vector_norm(candidate - x) / torch.clamp_min(
            torch.linalg.vector_norm(candidate), 1.0e-20
        )
        x, loss_x, grad_x, t_k = candidate, loss_candidate, grad_candidate, t_next
        if not fixed:
            step *= grow_factor
        logger.info(
            f"[PID {os.getpid()}] [FISTA Iter {iteration}/{max_its}] "
            f"loss={float(loss_x):.6e}; rel_change={float(rel_change):.6e}; step={step:.6e}"
        )

    if cost_dev.type == "cuda":
        torch.cuda.synchronize(cost_dev)
    elapsed = time.perf_counter() - t0
    mem_info = dutils.gpu_mem_str(cost_dev) if cost_dev.type == "cuda" else ""
    logger.info(
        f"[Timing] FISTA (cost_dev={cost_dev}, positivity={positivity}) took {elapsed:.2f} s; "
        f"final loss={float(loss_x):.6g}"
        f"; objective_evaluations={objective_evaluations}"
        f"; quadratic_refreshes={quadratic_refreshes}"
        + (f" | {mem_info}" if mem_info else "")
    )
    return x.detach().cpu().numpy()
