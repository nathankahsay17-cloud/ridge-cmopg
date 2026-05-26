from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

template_path = ROOT / "configs" / "config.example.yaml"
seeds_path = ROOT / "configs" / "seeds.txt"

with open(template_path, "r") as f:
    template = yaml.safe_load(f)

seeds = [
    int(x.strip())
    for x in seeds_path.read_text().splitlines()
    if x.strip() and not x.strip().startswith("#")
]

for seed in seeds:
    cfg = dict(template)
    cfg["split"] = dict(cfg.get("split", {}))
    cfg["split"]["random_seed"] = seed

    out = ROOT / f"config.seed{seed}.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print("Wrote", out)
