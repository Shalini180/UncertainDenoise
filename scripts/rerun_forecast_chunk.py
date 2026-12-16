"""Resumable rerun of Step 27 for one network, in time-limited chunks."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_grad_enabled(False); torch.set_num_threads(4)
sys.path[:0] = ["src"]
from udenoise.config import load_config, resolve
from udenoise.fmd_summary import even_subset
from udenoise.fmd_train import load_fovs, split_pairs
from udenoise.forecast_run import jobs, train_alpha, image_record, ALPHA_MIN, ALPHA_MAX
from udenoise.models import get_device, load_model
RUN, BUDGET = "hold_widefield_s2", float(sys.argv[1]) if len(sys.argv) > 1 else 140
t0 = time.time()
cfg = load_config("configs/fmd.yaml")
fcfg = cfg["forecast"]; dose, patch = float(fcfg.get("dose", 4)), int(cfg["fmd"]["patch"])
job = next(j for j in jobs(cfg, "runs_lomo", "results_lomo") if j["run"] == RUN)
device = get_device(fcfg.get("device", "auto"))
den = load_model(resolve(job["model"]), device)
acache = Path(os.environ["HOME"]) / "alpha_wf2.json"
if acache.exists():
    a_raw, a_true = json.loads(acache.read_text())
else:
    val = load_fovs(job["fmd"], split_pairs(job["fmd"], "val"))
    a_raw, a_true = train_alpha(den, val, fcfg.get("alpha_counts", [1, 2, 4]), patch, device)
    acache.write_text(json.dumps([a_raw, a_true]))
a_pred = float(np.clip(a_raw, ALPHA_MIN, ALPHA_MAX))
part = Path(os.environ["HOME"]) / "wf2_partial.csv"
done = pd.read_csv(part) if part.exists() else pd.DataFrame()
keys = set(zip(done["cond"], done["config"], done["fov"].astype(str))) if len(done) else set()
rows, total, finished = [], 0, True
for cond in job["conditions"]:
    pairs = even_subset(split_pairs(job["fmd"], cond["split"]), cond.get("max_fovs"))
    total += len(pairs)
    for (config, fov) in pairs:
        if (cond["name"], config, str(fov)) in keys:
            continue
        if time.time() - t0 > BUDGET:
            finished = False; break
        f = load_fovs(job["fmd"], [(config, fov)])[0]
        rec = image_record(den, f, a_pred, dose, patch, device)
        rows.append({"run": RUN, "cond": cond["name"], "config": f.config, "fov": f.fov,
                     "dose": dose, "acq_dir": job["acq_dir"], "alpha_train_raw": a_raw,
                     "alpha_train_true": a_true, **rec})
    if not finished:
        break
out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
out.to_csv(part, index=False)
print(f"alpha raw {a_raw:.3f} used {a_pred:.3f}; {len(out)}/{total} images; {time.time()-t0:.0f}s")
if len(out) == total:
    out.to_csv("results_forecast/runs/" + RUN + ".csv", index=False)
    print("COMPLETE")
