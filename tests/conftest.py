import numpy as np
import pytest
from skimage import data


@pytest.fixture(scope="session")
def camera():
    return (data.camera()[:256, :256] / 255.0).astype(np.float32)


@pytest.fixture(scope="session")
def smoke_root(tmp_path_factory):
    """Tiny dataset from scikit-image's bundled photos (same as scripts/make_smoke_data.py)."""
    import subprocess
    import sys
    from pathlib import Path

    root = tmp_path_factory.mktemp("smoke")
    proj = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, str(proj / "scripts" / "make_smoke_data.py"), str(root)],
        check=True,
        env={"PYTHONPATH": str(proj / "src"), "PATH": ""},
    )
    return root
