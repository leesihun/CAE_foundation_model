# UCAE: universal CAE encoder-decoder (stage 1)

Implements `paper/methodology/encoder_decoder_design.md` (sections 1-6.1): one encoder and one decoder, used for
table A (physics field) and table B (coordinates + conditions) of every node. Laid out like an AI-CAE4ALL method
(`methods/<Name>/` + `configs/<Name>/`), so the port is a copy; see `port/PORT.md`.

## Run

From this folder (cwd = `methods/UCAE`, like every AI-CAE4ALL method; Python 3.10, torch, numpy, h5py, pytest):

```
python -m pytest -q tests/                                                    # no data or GPU needed
python UCAE_main.py --config ../../configs/UCAE/smoke/config_train_ucae.txt       # CPU, checks that training runs
python UCAE_main.py --config ../../configs/UCAE/structural/config_train_ucae.txt  # stage-1 training
python UCAE_main.py --config ../../configs/UCAE/structural/config_infer_ucae.txt  # relative L2, decoded scale
python misc/check_data.py ../../dataset/foundation_model/structural/<name>.h5   # checks a new .h5 file (reads only)
python misc/sweep.py --stage 1                                                 # writes sweep configs, runs nothing
```

`mode` (train | inference) is inside the config. Paths are `../../dataset/...` and `../../output/...`; in this
repository `dataset` is a link to `F:/CAE_datasets` (the same as in AI-CAE4ALL).

## Files

| File | Content |
|---|---|
| `UCAE_main.py` | Entrypoint: `--config`, banner, dispatch on `mode` |
| `general_modules/load_config.py` | Native AI-CAE4ALL parser (verbatim, plus the path key `cache_dir`) |
| `general_modules/config_validation.py` | Defaults and checks (unknown keys, types, required keys per mode) |
| `general_modules/resume_state.py` | Byte-for-byte copy of AI-CAE4ALL's (md5 `92b7ca881266b048d8dbe0032370290f`); never edit here |
| `general_modules/names.py` | Closed name table (48 names: 3 coordinates, 23 physics field, 22 conditions; append only) |
| `general_modules/data.py` | Reads the structural `.h5` files (SI only, rows named by the name table); table A at time n, table B of the step n -> n+1; data cache |
| `general_modules/preprocess.py` | mu, s, v = asinh((y - mu)/s), vbar, ell and the inverse |
| `general_modules/batch.py` | Nodes as the batch dimension of the channel attention (padded channel axis + mask) |
| `model/ucae.py` | Encoder, decoder, channel mean over I_k, stage-1 loss |
| `training_profiles/single_training.py` | Stage 1; epochs of `steps_per_epoch` steps; AdamW, warmup + cosine, 32-bit (`use_amp False`); resume |
| `training_profiles/setup.py` | Device, datasets, epoch log file |
| `inference_profiles/reconstruction.py` | Relative L2 per channel with the DECODED mean and scale -> `results.json`, `summary.txt`; diagnostics per table: `true_scale` (relative L2 with the true scale), `peak` (99.9th percentile), `top1` (relative L2 at the 1 % of nodes with the largest values) |
| `misc/check_data.py` | Checks new `.h5` files against the storage rules below (reads only) |
| `misc/sweep.py` | Hyperparameter sweep configs (below) |
| `tests/` | config + sweep, model, file format + data cache + channel selection + data check, training + inference end to end (all synthetic; no data needed) |

## Config keys

| Group | Keys |
|---|---|
| Common | `model ucae`, `mode`, `gpu_ids` (one id, -1 = CPU), `seed` |
| Data | `dataset_dir` (folder), `datasets` (file stems: `<name>.h5` + `<name>_infer.h5`), `channels` (only these + x, y, z; leave out = all), `cache_dir`, `use_data_cache`, `dataset_sampling_power`, `max_analyses`, `max_nodes`, `time0_share` |
| Network | `latent_dim` (d), `encoder_blocks` (L), `decoder_blocks` (M), `head_size` (h = d / head_size) |
| Loss | `lambda_vbar`, `lambda_ell` |
| Training | `training_epochs`, `steps_per_epoch`, `warmup_epochs`, `batch_size`, `grad_accum_steps` (one step = `grad_accum_steps` × `batch_size` samples), `learningr`, `weight_decay`, `max_grad_norm`, `use_amp`, `num_workers`, `prefetch_factor`, `num_threads`, `val_interval`, `val_batches`, `resume_training`, `resume_interval_minutes` |
| Inference | `inference_output_dir`, `infer_max_analyses`, `infer_max_times`, `infer_chunk_size` |

Outputs: `modelpath` (latest model at every `val_interval` epoch and at the end), `log_file_dir` (AI-CAE4ALL epoch
log: `Elapsed: ...s Epoch k TrainOpt ... Valid ... LR: ...`), `loss_parts.log` beside it (loss terms per table).
Write `0.0005`, not `5e-4`: the native parser keeps `5e-4` as text and the check rejects it.

## Data format

Every file in `dataset_dir` (AI-CAE4ALL mesh HDF5):

- root attribute `unit_system = "SI"` (other files are refused);
- `metadata/feature_names`: one name per row, from `names.py`, plus the label rows `node_type`, `part_id` (stored,
  not read); row order x, y, z -> physics field -> conditions -> labels;
- `data/{id}/nodal_data`: float32, rows x times x nodes; NaN = no value at that node, 0 is a value;
- time 0 is stored (static: unloaded, results 0; transient: initial condition), at least 2 times;
- every row holds the value AT time n: table A at n = physics field at n, table B of step n -> n+1 = coordinates
  (time 0) + condition rows at n+1.

Scope of the name table (2026-12-24): 3D solids, isotropic materials, static and transient, linear and nonlinear
(plasticity, Neo-Hookean rubber, large deformation, contact). Cauchy stress, logarithmic strain, tensor shear strain;
loads as traction (Pa) on the loaded surface only, never nodal forces; constraints as prescribed_displacement (fixed
nodes 0, others NaN); friction_coefficient only on contact surfaces; part_id required for assemblies.

## Data loading

1. Start: per dataset the list of analyses (no values read); training analyses identical to a validation analysis or
   an earlier training one are dropped (list cached in `cache_dir`).
2. Batch i is fixed by (seed, i). A sample: dataset d with P ~ (number of analyses)^`dataset_sampling_power`, an
   analysis, a time n (n = 0 with probability `time0_share`, else uniform over 1 ... times-1); table A at n and table B of the step leading to n; statistics over all nodes; then
   `max_nodes` random nodes: a block of a fixed random order of the nodes, from a random start.
3. `num_workers` processes build batches ahead (`prefetch_factor`), pinned memory on CUDA.
4. With `use_data_cache true` the h5 values are written once, uncompressed (float32, bit-identical), to `cache_dir`,
   together with mu, s of every (analysis, time). Layout: times x nodes x rows with the nodes in the fixed random
   order, so a sample is one contiguous read (512 nodes x 35 rows = 72 KB) and a hard disk is fast enough; rows
   without any value are left out. The cache holds every channel, so changing `channels` does not rebuild it.
5. Validation every `val_interval` epochs, per dataset: `val_batches` fixed batches of the `_infer.h5` file and the
   same number from the training file (`train_fixed`); per-dataset losses in `loss_parts.log`.

## Hyperparameter sweep (planned, nothing launched)

Every run keeps the training budget of the base config, so runs compare at equal steps. Selection: median over
validation analyses of the table-A relative L2 with the decoded mean and scale; a smaller model wins when the
difference is below the seed spread of stage 7.

| Stage | What | Values | Runs |
|---|---|---|---|
| 1 | learning rate | `learningr` 0.0002, 0.0005, 0.001 | 3 |
| 2 | token size | `latent_dim` 32, 64, 128, 256 (L of the base) | 4 |
| 3 | encoder depth | `encoder_blocks` 1, 2, 4, 8 at the best d (one of them already run in stage 2) | 3 |
| 4 | head size | `head_size` 8, 16, 32 (only if d is a multiple) | <= 3 |
| 5 | decoder depth | `decoder_blocks` 1, 2, 4 | 3 |
| 6 | scale-loss weight | `lambda_ell` 1, 10, 100, 1000 | 4 |
| 7 | seeds | best and runner-up of stages 2-3, seeds 1 and 2 | 4 |

`python misc/sweep.py --stage 2 --best lr=0.0005` writes `configs/UCAE/sweep/s2_<run>/config_{train,infer}_ucae.txt`
with outputs in `output/ucae/sweep/s2_<run>/`.
