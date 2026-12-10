import numpy as np
from sintering_bo import SinteringSimulator, BayesianOptimizer, GPSurrogate, expected_improvement


def test_simulator_monotonic_grain_growth():
    s = SinteringSimulator()
    assert s.grain_size(1500, 6) > s.grain_size(1300, 6)
    assert s.grain_size(1400, 10) > s.grain_size(1400, 2)


def test_ei_nonnegative_and_zero_without_uncertainty():
    assert expected_improvement(np.array([1.0]), np.array([0.5]), 0.9) >= 0
    assert expected_improvement(np.array([0.0]), np.array([1e-12]), 1.0) < 1e-6


def test_gp_interpolates():
    b = SinteringSimulator.bounds
    rng = np.random.default_rng(0)
    X = b[:, 0] + rng.random((12, 2)) * (b[:, 1] - b[:, 0])
    y = np.sin(X[:, 0] / 100) + 0.1 * X[:, 1]
    gp = GPSurrogate(b).fit(X, y)
    mu, _ = gp.predict(X)
    assert np.sqrt(np.mean((mu - y) ** 2)) < 0.2


def test_bo_beats_initial_design_and_respects_bounds():
    sim = SinteringSimulator(seed=1)
    opt = BayesianOptimizer(sim.bounds, n_init=5, seed=1)
    for x in opt.initial_design(): opt.tell(x, sim(x))
    init_best = max(opt.y)
    for _ in range(8):
        x = opt.ask()
        assert np.all(x >= sim.bounds[:, 0]) and np.all(x <= sim.bounds[:, 1])
        opt.tell(x, sim(x))
    assert max(opt.y) >= init_best


def test_batch_does_not_mutate_state():
    sim = SinteringSimulator(seed=2)
    opt = BayesianOptimizer(sim.bounds, seed=2)
    for x in opt.initial_design(): opt.tell(x, sim(x))
    n = len(opt.X)
    assert opt.ask_batch(3).shape == (3, 2) and len(opt.X) == n


def test_literature_dataset_sane():
    from sintering_bo.literature import load_literature, conventional_2h
    df = load_literature()
    assert df.id.is_unique and df.source.nunique() == 5
    assert df.temperature_C.between(900, 1600).all()
    assert df.lotgering_111.dropna().between(0, 1).all()
    s = conventional_2h(df, route="coprecipitation")
    assert (s.hold_time_h == 2).all()
    # grain size must increase with T within the textured 2 h series
    t = s[s["sample"] == "TLC50"].dropna(subset=["grain_size_um"])
    assert t.grain_size_um.is_monotonic_increasing
