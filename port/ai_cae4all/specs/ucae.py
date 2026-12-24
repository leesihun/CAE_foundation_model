"""Draft launcher spec for UCAE, kept here until the port (target: AI-CAE4ALL/ai_cae4all/specs/ucae.py).

The native runtime (methods/UCAE/general_modules/config_validation.py) checks values in full; this spec lists the
keys, the required ones and the paths. dataset_dir is a FOLDER (<file>.h5 training, <file>_infer.h5 validation for
every name in `datasets`), so dataset_kind is None (no single-file mesh probe).
"""
from __future__ import annotations

from ..diagnostics import Severity
from .base import (
    MethodSpec,
    PathKind,
    PathRule,
    RESUME_KEYS,
    SPLIT_KEYS,
    SpecValidationContext,
    as_list,
    validate_common_values,
    validate_resume,
)

UCAE_KEYS = frozenset(
    {
        "model", "mode", "gpu_ids", "seed",
        "dataset_dir", "datasets", "channels", "cache_dir", "modelpath", "log_file_dir", "inference_output_dir",
        "use_data_cache", "dataset_sampling_power", "max_analyses", "max_nodes", "time0_share",
        "latent_dim", "encoder_blocks", "decoder_blocks", "head_size",
        "lambda_vbar", "lambda_ell",
        "training_epochs", "steps_per_epoch", "warmup_epochs", "batch_size", "grad_accum_steps",
        "learningr", "weight_decay",
        "max_grad_norm", "use_amp", "num_workers", "prefetch_factor", "num_threads", "val_interval",
        "val_batches",
        "infer_max_analyses", "infer_max_times", "infer_chunk_size",
    }
)


def validate_ucae(ctx: SpecValidationContext) -> None:
    validate_common_values(ctx)
    values = ctx.values
    if len(as_list(values.get("gpu_ids", 0))) > 1:
        ctx.add("UCAE-GPU-001", Severity.ERROR, "UCAE trains on one GPU; give a single gpu_ids value.",
                field_name="gpu_ids")
    if not as_list(values.get("datasets", [])):
        ctx.add("UCAE-DATA-001", Severity.ERROR, "datasets must name at least one file stem.", field_name="datasets")
    if "train_ratio" in values and values["train_ratio"] != 1:
        ctx.add("UCAE-SPLIT-001", Severity.ERROR,
                "train_ratio must be 1.0: UCAE validates on the separate <file>_infer.h5 files.",
                field_name="train_ratio")
    d, hs = values.get("latent_dim", 128), values.get("head_size", 16)
    if isinstance(d, int) and isinstance(hs, int) and hs > 0 and d % hs:
        ctx.add("UCAE-NET-001", Severity.ERROR, f"latent_dim ({d}) must be a multiple of head_size ({hs}).",
                field_name="latent_dim")


def build_ucae_spec() -> MethodSpec:
    return MethodSpec(
        spec_id="ucae",
        display_name="UCAE",
        model_ids=("ucae",),
        repository="methods/UCAE",
        entrypoint="UCAE_main.py",
        valid_modes=("train", "inference"),
        known_keys=UCAE_KEYS | RESUME_KEYS | SPLIT_KEYS,
        required_by_mode={
            "train": frozenset({"dataset_dir", "datasets", "modelpath", "log_file_dir"}),
            "inference": frozenset({"dataset_dir", "datasets", "modelpath", "inference_output_dir"}),
        },
        recommended_by_mode={"train": frozenset({"seed", "cache_dir", "training_epochs", "steps_per_epoch",
                                                 "batch_size", "learningr"})},
        defaults={"seed": 0, "cache_dir": "../../output/ucae/cache"},
        path_rules=(
            PathRule("dataset_dir", PathKind.INPUT_DIR, frozenset({"train", "inference"})),
            PathRule("modelpath", PathKind.OUTPUT_FILE, frozenset({"train"})),
            PathRule("modelpath", PathKind.INPUT_FILE, frozenset({"inference"})),
            PathRule("log_file_dir", PathKind.OUTPUT_FILE, frozenset({"train"})),
            PathRule("inference_output_dir", PathKind.OUTPUT_DIR, frozenset({"inference"})),
        ),
        validators=(validate_ucae, validate_resume),
        import_modules=("torch", "h5py", "numpy"),
        dataset_kind=None,
    )
