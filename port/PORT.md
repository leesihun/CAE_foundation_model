# Port of UCAE into AI-CAE4ALL (not done yet; only when asked)

This repository mirrors the AI-CAE4ALL layout, so the port is a copy plus four small launcher edits.

1. Copy `methods/UCAE/` -> `AI-CAE4ALL/methods/UCAE/` and `configs/UCAE/` -> `AI-CAE4ALL/configs/UCAE/`
   (without `__pycache__`; `configs/UCAE/sweep/` only if it should be checked in).
2. Copy `port/ai_cae4all/specs/ucae.py` -> `AI-CAE4ALL/ai_cae4all/specs/ucae.py`; export `build_ucae_spec` in
   `ai_cae4all/specs/__init__.py`; add it to `OPTIONAL_SPEC_BUILDERS` in `ai_cae4all/registry.py` (it registers only
   when `methods/UCAE/` exists, like SAR and LDGN).
3. Add `"cache_dir"` to `PATH_KEYS` in `ai_cae4all/config_parser.py` (already in the native `load_config.py`).
4. Add the row `ucae | methods/UCAE/ | UCAE_main.py | README.md` to the method table of `AI-CAE4ALL/CLAUDE.md`.

Checks after the copy, from AI-CAE4ALL:

```
md5sum methods/*/general_modules/resume_state.py        # UCAE's copy must equal the others
cd methods/UCAE && python -m pytest -q tests/ && cd ../..
python AI_CAE4ALL_main.py --audit-configs
python AI_CAE4ALL_main.py --config configs/UCAE/smoke/config_train_ucae.txt --check
```

Checked here on 2026-12-24 (AI-CAE4ALL only imported, not changed): the launcher preflight with this spec passes
all four configs except the expected missing checkpoint of the two inference configs; the native probe
(`ai_cae4all/native_probe.py`) returns ok for all four.

Data: `dataset_dir` is a folder (`../../dataset/foundation_model/structural`) because the launcher requires one path
per path key; the files are `<file>.h5` (training) and `<file>_infer.h5` (validation) for every name in `datasets`.
