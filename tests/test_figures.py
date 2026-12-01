from pathlib import Path

import pandas as pd

from udenoise.figures import edge_figure, pick_examples


def test_pick_examples_one_per_condition():
    names = [f"BSD68_sigma{s}_test00{i}" for s in (15, 25, 70, 90) for i in (1, 2)]
    names += ["PolyU_real_Canon5D2_5_160_3200_chair_11", "Set12_sigma25_01"]
    pick = [p.stem for p in pick_examples(Path(n + ".npz") for n in names)]
    assert pick[:4] == [
        "BSD68_sigma25_test001",
        "BSD68_sigma70_test001",
        "BSD68_sigma90_test001",
        "PolyU_real_Canon5D2_5_160_3200_chair_11",
    ]
    assert len(pick) == 6 and len(set(pick)) == 6


def test_edge_figure(tmp_path):
    runs = {}
    for name, edge in (("a", 55), ("b", 75)):
        rows = [
            {"set": s, "cond": c, "source": src, "selectivity": 0.5}
            for s in ("BSD68", "Set12")
            for c in ("sigma25", "sigma70", "real")
            for src in ("aleatoric", "handcrafted", "random")
        ]
        (tmp_path / name).mkdir()
        pd.DataFrame(rows).to_csv(tmp_path / name / "routing_summary.csv", index=False)
        runs[f"trained ≤ {edge}"] = (tmp_path / name, edge)
    edge_figure(runs, tmp_path / "edge.png")
    assert (tmp_path / "edge.png").stat().st_size > 10_000
