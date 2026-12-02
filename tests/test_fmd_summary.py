"""Step 20 summary numbers on synthetic curves with known answers."""

import numpy as np
import pandas as pd
import pytest

from udenoise.fmd_summary import even_subset, summarize


def _tables(offset_db=1.0, rounds=12, frac=0.25):
    curves, uni = [], []
    for fov in ("19", "20"):
        key = {"cond": "seen", "config": "Confocal_X", "fov": fov}
        for n in (1, 2, 3, 4, 6, 8):
            uni.append({**key, "dose": float(n), "psnr": 30 + 10 * np.log10(n)})
        for sig, off in (("good", offset_db), ("random", 0.0)):
            for r in range(rounds + 1):
                dose = 1 + frac * r
                rec = {**key, "signal": sig, "round": r, "dose": dose,
                       "psnr": 30 + 10 * np.log10(dose) + (off if r else 0.0)}
                if r < rounds:  # true gains: chosen / random expectation / oracle
                    rec.update(chosen=2.0 if sig == "good" else 1.0, random=1.0, oracle=3.0)
                curves.append(rec)
    return pd.DataFrame(curves), pd.DataFrame(uni)


def test_summary_known_answers():
    s = summarize(*_tables(), n_boot=50).set_index("signal")
    good, rnd = s.loc["good"], s.loc["random"]
    assert good["dose_end"] == pytest.approx(4.0)
    assert good["gain_vs_uniform_end"] == pytest.approx(1.0, abs=1e-9)
    assert good["gain_vs_uniform_d2"] == pytest.approx(1.0, abs=1e-9)
    assert good["gain_end_ci_lo"] == pytest.approx(1.0) and good["beats_uniform_share"] == 1.0
    # uniform needs 4 * 10^(1/10) frames for 1 dB more than 4 frames: saving 1 - 10^(-0.1)
    assert good["uniform_dose_equivalent"] == pytest.approx(4 * 10**0.1, rel=1e-6)
    assert good["light_saving"] == pytest.approx(1 - 10**-0.1, rel=1e-6)
    assert good["selectivity"] == pytest.approx(0.5) and good["selectivity_round1"] == 0.5
    assert rnd["selectivity"] == pytest.approx(0.0) and rnd["gain_vs_uniform_end"] == 0.0
    assert rnd["light_saving"] == pytest.approx(0.0, abs=1e-9)


def test_summary_beyond_measured_range_is_nan():
    s = summarize(*_tables(offset_db=5.0), n_boot=10).set_index("signal")
    assert np.isnan(s.loc["good", "uniform_dose_equivalent"])  # better than 8 uniform frames


def test_even_subset():
    pairs = [("c", str(i)) for i in range(60)]
    sub = even_subset(pairs, 10)
    assert len(sub) == 10 and sub[0] == pairs[0] and sub[-1] == pairs[-1]
    assert even_subset(pairs, None) == pairs and even_subset(pairs[:5], 10) == pairs[:5]


def test_aggregate_runs():
    from udenoise.fmd_summary import aggregate_runs

    rows = pd.DataFrame(
        [
            {"fold": "f", "seed": s, "cond": "unseen", "signal": "er", "gain_vs_uniform_end": g,
             "light_saving": g / 10, "selectivity": 0.5}
            for s, g in ((0, 0.2), (1, -0.1), (2, 0.5))
        ]
    )
    a = aggregate_runs(rows).iloc[0]
    assert a["n_seeds"] == 3 and a["seeds_beating_uniform"] == 2
    assert a["gain_vs_uniform_end_mean"] == pytest.approx(0.2)
    assert a["gain_vs_uniform_end_min"] == pytest.approx(-0.1)
    assert a["gain_vs_uniform_end_std"] == pytest.approx(0.3)


def test_lomo_figure(tmp_path):
    from udenoise.figures import lomo_figure

    rows = [
        {"fold": f, "seed": s, "cond": c, "signal": sig, "gain_vs_uniform_end": g + 0.1 * s}
        for f in ("hold_confocal", "hold_widefield")
        for s in (0, 1, 2)
        for c, g in (("seen", 1.0), ("unseen", -0.2))
        for sig in ("learned_variance", "expected_reduction", "random", "oracle")
    ]
    lomo_figure(pd.DataFrame(rows), tmp_path / "lomo.png")
    assert (tmp_path / "lomo.png").stat().st_size > 20_000
