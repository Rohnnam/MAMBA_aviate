# Decision records

## DEC-01
Phase/task: P0.5
Rule: none. The PLAN lists packages without versions. R10 needs one fixed set before lock-P0.
Inputs: `mamba-ssm` 2.3.2.post1 needs `triton>=3.5.0`, which needs torch 2.9 or newer. `tsai` 0.4.1 needs `torch<2.8`. `tsai` 1.0.x needs `torch>=2.12`. Python 3.11 on an RTX 4060 laptop GPU.
Result: torch 2.10.0+cu128 with the prebuilt `mamba-ssm` 2.3.2.post1 and `causal-conv1d` 1.6.2.post1 wheels for cu12 / torch 2.10. `tsai` 0.2.17, installed with `--only-binary=:all:` (the `sktime` source build fails). `pytz` and `ipython` are added because `tsai` 0.2.17 imports them and does not declare them. A pip constraint file holds torch and triton during installs. `pip check` reports no broken requirements. Only `tsai.models.InceptionTime` is checked (GPU forward and backward under bf16). `from tsai.all import *` does not work. P3.9 does not need it. The InceptionTime defaults are those of `tsai` 0.2.17.
Script: `scripts/p0_setup.sh` writes `requirements.lock` (commit: see `git log -- requirements.lock`).

## DEC-02
Phase/task: P0.1
Rule: none. This is a disk limit on the development machine, not a PLAN rule.
Inputs: The repository partition has about 17 GB free. NGAFID is about 4.3 GB raw, plus caches. The root partition has about 88 GB free.
Result: `data/raw/ngafid`, `data/raw/ncmapss`, `data/cache/ngafid`, and `data/cache/ncmapss` are symbolic links into `/opt/fleetstate-data`. All PLAN paths stay the same. Git does not track the four links (see `.gitignore`). The files `data/raw/*.sha256` stay in the repository.
Script: `scripts/p0_setup.sh`.
