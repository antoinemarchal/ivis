"""FISTA step rules (ivis.optim.solvers.optimize_torch_fista) on a small quadratic: the constant step (step_mode='fixed', step = step_factor / L with L from a
deterministic power iteration), the line-search tolerance of the adaptive step, and that tolerance 0 is the previous solver bit for bit."""
import numpy as np
import pytest
import torch

from ivis.optim import solvers


class Quad:
    """loss = 0.5 x'Hx - b'x, H = B'B + 0.1 I: the contract of a Gram model (fixed quadratic objective, objective() sets x.grad)."""
    supports_quadratic_gradient_reuse = True

    def __init__(self, seed=3, n=20, shape=(4, 5)):
        rng = np.random.default_rng(seed)
        B = rng.normal(size=(30, n))
        self.H = torch.tensor(B.T @ B + 0.1 * np.eye(n), dtype=torch.float64)
        self.b = torch.tensor(rng.normal(size=n), dtype=torch.float64)
        self.shape = shape

    def objective(self, x, device=None, compute_grad=True, **params):
        v = x.detach().reshape(-1)
        if compute_grad:
            x.grad = (self.H @ v - self.b).reshape(x.shape).clone()
        return 0.5 * (v @ self.H @ v) - self.b @ v

    def apply_normal_operator(self, x, device=None, **params):
        return (self.H @ x.reshape(-1)).reshape(x.shape)


class QuadNoOperator(Quad):
    """The same quadratic WITHOUT apply_normal_operator (like Classic3D / Classic3D_optimized): L must come from gradient differences."""
    apply_normal_operator = property(lambda self: (_ for _ in ()).throw(AttributeError))


def run(model, its=75, positivity=True, **kw):
    return solvers.optimize_torch_fista(model=model, x_init=np.zeros(model.shape), dtype=torch.float64, max_its=its, cost_dev=torch.device("cpu"),
                                        optim_dev=torch.device("cpu"), params={}, positivity=positivity, **kw)


def lmax(model):
    return float(np.linalg.eigvalsh(model.H.numpy()).max())


def lipschitz(model, **kw):
    return solvers._estimate_lipschitz_power(model=model, x_shape=model.shape, dtype=torch.float64, cost_dev=torch.device("cpu"), params={}, **kw)


# the adaptive solver of the commit before the step options (44a11e6) on Quad(), 75 iterations, positivity=True
LEGACY = np.array([0.005110345869050269, 0.0, 0.018159234668563687, 0.0, 0.03191952774183737, 0.0, 0.016481876108369632, 0.016458821089293127, 0.0, 0.0,
                   0.0, 0.0, 0.0, 0.026766860644153418, 0.07550200151144122, 0.036419402251397996, 0.05329083211510604, 0.07000790810563003, 0.08830111417968137, 0.0])
LEGACY_WARMUP = np.array([0.4294174842882509, 0.17564103503660633, 0.31758518098583877, -0.39932713863676406, 0.29510102267500943, -0.23623985405878536,
                          -0.3908021556576721, 0.7360128807583468, -0.3193914424763178, -0.18958092650089486, -0.2857557071036912, -0.1031205823188307,
                          -1.1348340385856184, 0.6164844993937825, 1.0477356375462408, -0.06341382106521239, 0.3449311557407556, -0.0496329961813666,
                          0.051149204611654675, -0.8554690414672113])


def test_tolerance_zero_is_the_previous_adaptive_solver_bit_for_bit():
    m = Quad()
    np.testing.assert_allclose(run(m, step_mode="adaptive", line_search_tolerance=0.0).reshape(-1), LEGACY, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(run(m, step_mode="adaptive", line_search_tolerance=0.0, positivity_floor_warmup_iterations=45).reshape(-1), LEGACY_WARMUP, rtol=1e-12, atol=1e-15)


def test_defaults_are_the_documented_ones():
    m = Quad()
    assert np.array_equal(run(m), run(m, step_mode="fixed", step_factor=0.85))                                  # the default is the constant step 0.85 / L
    assert np.array_equal(run(m, step_mode="adaptive"), run(m, step_mode="adaptive", line_search_tolerance=0.05))   # and the adaptive step carries the tolerance 0.05


def test_adaptive_with_tolerance_reaches_the_same_minimiser_as_without():
    m = Quad()
    a, b = run(m, its=3000, step_mode="adaptive", line_search_tolerance=0.0), run(m, its=3000, step_mode="adaptive")
    assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-5


def test_lipschitz_power_iteration_matches_eigenvalue_and_is_deterministic():
    m = Quad()
    a, b = lipschitz(m, power_iters=300, rtol=1e-10), lipschitz(m, power_iters=300, rtol=1e-10)
    assert a == b
    assert abs(a[0] / lmax(m) - 1) < 1e-3
    assert abs(lipschitz(m, power_iters=300, rtol=1e-10, seed=7)[0] / lmax(m) - 1) < 1e-3
    assert a[0] <= lmax(m) * (1 + 1e-9)                 # power iteration approaches the eigenvalue from below


def test_lipschitz_from_gradient_differences_when_the_model_has_no_normal_operator():
    m = QuadNoOperator()
    assert not hasattr(m, "apply_normal_operator")
    assert abs(lipschitz(m, power_iters=300, rtol=1e-10)[0] / lmax(m) - 1) < 1e-3
    assert np.array_equal(run(m, step_mode="fixed", step_factor=0.7), run(Quad(), step_mode="fixed", step_factor=0.7))


def test_models_that_are_not_a_fixed_quadratic_are_refused():
    m = QuadNoOperator()
    m.supports_quadratic_gradient_reuse = False
    with pytest.raises(TypeError, match="Lipschitz"):
        run(m, step_mode="fixed", quadratic_gradient_reuse=False)


def test_fixed_step_reaches_the_adaptive_minimiser_and_keeps_positivity():
    m = Quad()
    xa, xf = run(m, its=3000, step_mode="adaptive"), run(m, its=3000, step_mode="fixed", step_factor=0.8)
    assert np.linalg.norm(xa - xf) / np.linalg.norm(xa) < 1e-5
    assert (xf >= 0).all()


def test_fixed_step_is_deterministic_and_smooth_in_the_data():
    m = Quad()
    x1, x2 = run(m, step_mode="fixed"), run(m, step_mode="fixed")
    assert np.array_equal(x1, x2)
    m2 = Quad()
    m2.b = m.b * (1 + 1e-9)
    assert np.linalg.norm(run(m2, step_mode="fixed") - x1) / np.linalg.norm(x1) < 1e-6      # no branching: a 1e-9 data change moves the result by O(1e-9)


def test_fixed_step_loss_decreases_and_explicit_step_equals_factor_over_L():
    m = Quad()
    f = lambda x: float(0.5 * torch.tensor(x.reshape(-1)) @ m.H @ torch.tensor(x.reshape(-1)) - m.b @ torch.tensor(x.reshape(-1)))
    assert f(run(m, step_mode="fixed")) < f(np.zeros(m.shape))
    L = lipschitz(m)[0]
    assert np.array_equal(run(m, step_mode="fixed", step_factor=0.7), run(m, step_mode="fixed", fixed_step=0.7 / L))


def test_too_large_step_is_an_error_not_a_silent_stall():
    m = Quad()
    with pytest.raises(RuntimeError, match="too large"):
        run(m, step_mode="fixed", fixed_step=50.0 / lmax(m))


def test_fixed_step_with_the_positivity_schedule():
    m = Quad()
    x1 = run(m, step_mode="fixed", positivity_floor_warmup_iterations=45)
    assert np.isfinite(x1).all() and np.array_equal(x1, run(m, step_mode="fixed", positivity_floor_warmup_iterations=45))


@pytest.mark.parametrize("kw", [dict(step_mode="constant"), dict(line_search_tolerance=-1.0), dict(line_search_tolerance=float("nan")),
                                dict(step_mode="fixed", step_factor=0.0), dict(step_mode="fixed", fixed_step=-1.0), dict(lipschitz_power_iters=0)])
def test_invalid_options_are_refused(kw):
    with pytest.raises(ValueError):
        run(Quad(), **kw)


def test_fixed_step_without_quadratic_gradient_reuse():
    m = Quad()
    a, b = run(m, quadratic_gradient_reuse=False), run(m, quadratic_gradient_reuse=False)
    assert np.isfinite(a).all() and np.array_equal(a, b)
    assert np.linalg.norm(a - run(m)) / np.linalg.norm(run(m)) < 1e-6            # same iterates up to the round-off of the gradient reuse
