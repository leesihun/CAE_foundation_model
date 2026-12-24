# Foundation model for CAE: universal encoder and decoder

One encoder and one decoder, with one set of weights, for structural finite-element analyses with different meshes,
quantities and magnitudes. One analysis instant is a table of N nodes × K named channels with a Boolean B (value present
or not). The channels are split into table A (physics field, the state at time n) and table B (coordinates and the
conditions of the step n → n+1); the same encoder turns each into one token of d numbers per node. The decoder turns a
token back into the values of every requested channel. A processor that maps the tokens of n to those of n+1 is planned
(stage 2); stage 1 trains the encoder and the decoder by reconstruction.

| Folder | Content |
|---|---|
| `methods/UCAE/` | **Code** of stage 1 (encoder, decoder, data, training, inference, sweep, tests), laid out like an AI-CAE4ALL method. Start with `methods/UCAE/README.md` |
| `configs/UCAE/` | Configs in AI-CAE4ALL format: `structural/` (train + inference), `smoke/` (tiny CPU run), `sweep/` (written by `misc/sweep.py`) |
| `port/` | Draft launcher spec and the steps of the later port into AI-CAE4ALL (`port/PORT.md`) |
| `dataset` | Link to `F:/CAE_datasets` (as in AI-CAE4ALL; not in git) |
| `paper/` | Not in git. `methodology/encoder_decoder_design.md` (the agreed design), `methodology/methodology.pdf` (paper), `UCAE_design_flow.pptx` (four slides: framework, preprocessing, encoder, decoder; script `methodology/src/flow_design.py`) |
| `experiments/ucae_v1/` | `joint_*`: preparation of the joint training datasets (Ariadne data), with the few modules it imports |
| `data/ariadne/` | Reference repository read by `joint_*` |
| `output/` | Generated files (not in git) |
| `archive/` | The earlier model: code, experiments, checkpoints, decks, page, film, audit, old paper drafts (not in git, only on this computer) |

Quick check, from `methods/UCAE` (every path in a config is relative to it, as in AI-CAE4ALL):

```
python -m pytest -q tests/
python UCAE_main.py --config ../../configs/UCAE/smoke/config_train_ucae.txt
```

The structural `.h5` files (SI) are read from the folder `dataset_dir` (`../../dataset/foundation_model/structural`).
