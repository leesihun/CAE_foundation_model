"""Config checks of the UCAE runtime (called by load_config on every parse) and the defaults.

The parser keeps the native AI-CAE4ALL quirks: a single value is a scalar, `1e-4` stays a string (write 0.0001),
strings are lowercased except PATH_KEYS. with_defaults() fills every key the config leaves out.
"""
from general_modules.names import NAMES

VALID_MODES = {'train', 'inference'}

DEFAULTS = {
    'model': 'ucae', 'mode': 'train', 'gpu_ids': 0, 'seed': 0,
    # data: dataset_dir is a FOLDER with <file>.h5 (training) and <file>_infer.h5 (validation / inference)
    'dataset_dir': '../../dataset/foundation_model/structural',
    'datasets': [],                 # file stems: <name>.h5 and <name>_infer.h5 in dataset_dir
    'channels': [],                 # use only these channels (+ x, y, z); leave the key out = every channel
    'cache_dir': '../../output/ucae/cache',
    'use_data_cache': False,        # uncompressed memory-mapped copy of the h5 values in cache_dir (fast reads)
    'dataset_sampling_power': 0.5,  # P(dataset) ~ (number of analyses)^power: 0 = equal, 1 = proportional
    'max_analyses': 0,              # > 0: only the first analyses of every dataset (quick runs)
    'max_nodes': 0,                 # random nodes kept per sample (0 = all); statistics use all nodes
    'time0_share': 0.02,            # share of samples at time 0 (unloaded state / initial condition)
    # network (design note 4-5)
    'latent_dim': 128,              # d
    'encoder_blocks': 2,            # L
    'decoder_blocks': 2,            # M
    'head_size': 16,                # heads h = d / head_size
    # loss (design note 6.1)
    'lambda_vbar': 1.0,
    'lambda_ell': 10.0,
    # training: one epoch = steps_per_epoch optimizer steps on random samples
    'training_epochs': 100, 'steps_per_epoch': 1000, 'warmup_epochs': 1,
    'batch_size': 8, 'grad_accum_steps': 1, 'learningr': 0.0005, 'weight_decay': 0.01, 'max_grad_norm': 1.0,
    'use_amp': False, 'num_workers': 0, 'prefetch_factor': 4, 'num_threads': 0,
    'val_interval': 1, 'val_batches': 4,
    'resume_training': False, 'resume_interval_minutes': 15,
    # inference (relative L2 with the decoded mean and scale)
    'infer_max_analyses': 0, 'infer_max_times': 10, 'infer_chunk_size': 65536,
}

REQUIRED = {
    'train': ('model', 'mode', 'gpu_ids', 'dataset_dir', 'datasets', 'modelpath', 'log_file_dir'),
    'inference': ('model', 'mode', 'gpu_ids', 'dataset_dir', 'datasets', 'modelpath', 'inference_output_dir'),
}
KNOWN = set(DEFAULTS) | {'modelpath', 'log_file_dir', 'inference_output_dir', 'train_ratio'}
PATHS = ('dataset_dir', 'cache_dir', 'modelpath', 'log_file_dir', 'inference_output_dir')
POSITIVE_INT = ('latent_dim', 'encoder_blocks', 'decoder_blocks', 'head_size', 'training_epochs',
                'steps_per_epoch', 'batch_size', 'grad_accum_steps', 'val_interval', 'infer_chunk_size')
NONNEGATIVE_INT = ('seed', 'max_analyses', 'max_nodes', 'warmup_epochs', 'num_workers', 'prefetch_factor',
                   'num_threads', 'val_batches', 'infer_max_analyses', 'infer_max_times')
NUMBER = ('time0_share', 'dataset_sampling_power', 'lambda_vbar', 'lambda_ell', 'learningr', 'weight_decay',
          'max_grad_norm', 'resume_interval_minutes', 'train_ratio')
BOOL = ('use_amp', 'resume_training', 'use_data_cache')


def _as_list(value):
    return value if isinstance(value, list) else [value]


def with_defaults(config):
    """A copy of the config with every missing key at its default and `datasets`, `channels` always lists."""
    out = dict(DEFAULTS, **config)
    out['datasets'] = _as_list(out['datasets'])
    out['channels'] = _as_list(out['channels'])
    return out


def validate_config(config, source='configuration'):
    errors = []
    unknown = sorted(set(config) - KNOWN)
    if unknown:
        errors.append(f"unknown keys {', '.join(unknown)}")
    if config.get('model', 'ucae') != 'ucae':
        errors.append(f"model must be ucae, got {config.get('model')!r}")
    mode = config.get('mode')
    if mode not in VALID_MODES:
        errors.append(f"mode must be one of {', '.join(sorted(VALID_MODES))}, got {mode!r}")
    for key in REQUIRED.get(mode, ()):
        if key not in config:
            errors.append(f"{key} is required in {mode} mode")
    for key in PATHS:
        if key in config and not isinstance(config[key], str):
            errors.append(f"{key} must be one path (no commas or spaces), got {config[key]!r}")
    for key in _as_list(config.get('datasets', [])):
        if not isinstance(key, str) or not key:
            errors.append(f"datasets must be file stems, got {key!r}")
    wrong = [c for c in _as_list(config.get('channels', [])) if c not in NAMES]
    if wrong:
        errors.append(f"channels {wrong} are not in the name table (general_modules/names.py)")
    for key in _as_list(config.get('gpu_ids', 0)):
        if not isinstance(key, int) or isinstance(key, bool):
            errors.append(f"gpu_ids must be integers (-1 = CPU), got {config['gpu_ids']!r}")
    if len(_as_list(config.get('gpu_ids', 0))) > 1:
        errors.append("UCAE trains on one GPU; give a single gpu_ids value")
    for key in POSITIVE_INT + NONNEGATIVE_INT:
        if key in config:
            v = config[key]
            if not isinstance(v, int) or isinstance(v, bool) or v < (1 if key in POSITIVE_INT else 0):
                errors.append(f"{key} must be an integer {'> 0' if key in POSITIVE_INT else '>= 0'}, got {v!r}")
    for key in NUMBER:
        if key in config and (isinstance(config[key], bool) or not isinstance(config[key], (int, float))):
            errors.append(f"{key} must be a number (write 0.0001, not 1e-4), got {config[key]!r}")
    for key in BOOL:
        if key in config and not isinstance(config[key], bool):
            errors.append(f"{key} must be true or false, got {config[key]!r}")
    if 'train_ratio' in config and config['train_ratio'] != 1:
        errors.append("train_ratio must be 1.0: UCAE validates on the separate <file>_infer.h5 files")
    d = config.get('latent_dim', DEFAULTS['latent_dim'])
    hs = config.get('head_size', DEFAULTS['head_size'])
    if isinstance(d, int) and isinstance(hs, int) and hs > 0 and d % hs:
        errors.append(f"latent_dim ({d}) must be a multiple of head_size ({hs})")
    power = config.get('dataset_sampling_power', 0.5)
    if isinstance(power, (int, float)) and not 0 <= power <= 1:
        errors.append(f"dataset_sampling_power must be in [0, 1], got {power!r}")
    share = config.get('time0_share', 0)
    if isinstance(share, (int, float)) and not 0 <= share <= 1:
        errors.append(f"time0_share must be in [0, 1], got {share!r}")
    if errors:
        raise ValueError(f"{source}: " + "; ".join(errors))
