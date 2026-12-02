import numpy as np
import pandas as pd

from udenoise import forecast as fc


def test_allocate_budget_bounds_and_order():
    rng = np.random.default_rng(0)
    v = rng.lognormal(0, 1.5, size=(8, 8))
    for alpha in (0.3, 1.0):
        for start in (1, 2):
            c = fc.allocate(v, alpha, start, 4, 25)
            assert c.dtype.kind == "i" and c.sum() == 4 * v.size
            assert c.min() >= start and c.max() <= 25
            order = np.argsort(v.ravel())
            assert (np.diff(c.ravel()[order]) >= -1).all()  # more error: (almost) never fewer
    flat = fc.allocate(np.ones((4, 4)), 0.5, 1, 4, 25)
    assert (flat == 4).all()
    assert (fc.allocate(v, 0.5, 1, 30, 25) == 25).all()


def test_forecast_closed_form_and_limits():
    rng = np.random.default_rng(1)
    v = rng.lognormal(0, 1.0, size=4000)
    # no floor (tiny start), no cap: Neyman's closed form
    f = fc.forecast(v, 1.0, 1e-6, 4.0, 1e9)
    assert abs(f["saving"] - (1 - np.mean(np.sqrt(v)) ** 2 / np.mean(v))) < 1e-6
    assert abs(fc.forecast(np.full(100, 3.0), 0.5, 1, 4, 25)["saving"]) < 1e-9  # even error: 0
    a = fc.forecast(v, 0.5, 1, 4, 25)
    b = fc.forecast(v ** 3, 0.5, 1, 4, 25)  # more uneven error: more to save
    assert 0 < a["saving"] < b["saving"] < 1 and a["gain_db"] > 0
    # gain and saving describe the same point on the even-imaging curve
    assert abs(10 ** (a["gain_db"] / 10) - (1 / (1 - a["saving"])) ** 0.5) < 1e-9


def test_decay_exponent_and_equivalent_saving():
    d = np.array([1, 2, 4, 8.0])
    assert abs(fc.decay_exponent(d, 3 * d ** -0.6) - 0.6) < 1e-9
    u = pd.DataFrame({"dose": d, "psnr": 30 + 3 * np.log2(d)})
    assert abs(fc.equivalent_saving(36, 2.0, u) - 0.5) < 1e-9  # 36 dB needs 4 even frames
    assert abs(fc.equivalent_saving(39, 4.0, u) - 0.5) < 1e-9  # past the curve: extended
    assert abs(fc.equivalent_saving(30 + 3 * np.log2(3), 3.0, u)) < 1e-9


def test_realized_and_switch():
    rows, curves, uni = [], [], []
    for i, (cond, cfg, g, f) in enumerate([("seen", "Confocal_A", 1.0, 0.4),
                                            ("seen", "WideField_A", -0.2, 0.01),
                                            ("unseen", "WideField_B", -0.3, 0.005),
                                            ("unseen", "Confocal_B", 0.8, 0.3)]):
        fov = str(i)
        for dose in (1, 2, 4, 8):
            uni.append({"cond": cond, "config": cfg, "fov": fov, "dose": dose,
                        "psnr": 30 + 2 * np.log2(dose)})
        for sig in ("expected_reduction", "oracle"):
            curves.append({"cond": cond, "config": cfg, "fov": fov, "signal": sig, "round": 12,
                           "dose": 4.0, "psnr": 34 + g})
        rows.append({"run": "r", "cond": cond, "config": cfg, "fov": fov, "dose": 4.0,
                     "psnr_oneshot": 34 + g, "psnr_probe_pred": 34 + g, "psnr_probe_meas": 34 + g,
                     **{k: f for k in fc.FORECASTS}})
    rd = fc.realized(pd.DataFrame(rows), {"r": pd.DataFrame(curves)}, {"r": pd.DataFrame(uni)})
    assert np.allclose(rd["gain_expected_reduction"], [1.0, -0.2, -0.3, 0.8])
    assert rd["saving_oneshot"].iloc[0] > 0 > rd["saving_oneshot"].iloc[1]
    q = fc.forecast_quality(rd)
    assert np.isclose(q[q.images == "all images"]["spearman"], 1.0).all()
    sw = fc.switch_rule(rd, "F_meas_probe", "oneshot", rd["cond"] == "seen")
    assert 0.01 < sw["tau"] < 0.4
    assert list(sw["adapted"]) == [True, False, False, True]
    assert np.allclose(sw["gain"], [1.0, 0, 0, 0.8])
    assert set(fc.by_group(rd, ["gain_oneshot"]).index) == {
        "Confocal, trained on", "Wide-field, trained on",
        "Wide-field, held out", "Confocal, held out"}


def test_report_from_files(tmp_path):
    rows, curves, uni = [], [], []
    for i, (cond, cfg, g, f) in enumerate([("seen", "Confocal_A", 1.0, 0.4),
                                            ("seen", "WideField_A", -0.2, 0.01),
                                            ("unseen", "WideField_B", -0.3, 0.005),
                                            ("unseen", "Confocal_B", 0.8, 0.3)]):
        for dose in (1, 2, 4, 8):
            uni.append({"cond": cond, "config": cfg, "fov": i, "dose": dose,
                        "psnr": 30 + 2 * np.log2(dose)})
        for sig in ("expected_reduction", "oracle"):
            curves.append({"cond": cond, "config": cfg, "fov": i, "signal": sig, "round": 12,
                           "dose": 4.0, "psnr": 34 + g})
        rows.append({"run": "r", "acq_dir": str(tmp_path), "cond": cond, "config": cfg, "fov": i,
                     "dose": 4.0, "alpha_train": 0.5, "alpha_train_true": 0.5, "alpha_probe": 0.6,
                     "psnr_oneshot": 34 + g, "psnr_probe_pred": 34, "psnr_probe_meas": 34 + g,
                     **{k: f for k in fc.FORECASTS}})
    pd.DataFrame(curves).to_csv(tmp_path / "curves.csv", index=False)
    pd.DataFrame(uni).to_csv(tmp_path / "uniform.csv", index=False)
    t = fc.report(pd.DataFrame(rows))
    assert len(t["realized"]) == 4 and np.isclose(t["realized"]["gain_probe_pred"], 0).all()
    sw = t["switch"]
    one = sw[(sw.forecast == "F_meas_probe") & (sw.policy == "oneshot")].set_index("group")
    wf, co = one.loc["Wide-field, held out"], one.loc["Confocal, held out"]
    assert wf["switch"] == 0 > wf["always"]
    assert np.isclose(co["switch"], 0.8) and np.isclose(co["always"], 0.8)
