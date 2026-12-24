"""Config parsing and validation (native AI-CAE4ALL format), the checked-in configs, and the sweep writer."""
import glob
import os

import pytest

from general_modules.config_validation import DEFAULTS, validate_config, with_defaults
from general_modules.load_config import load_config, parse_value
from misc.sweep import GRID, SEEDS, rewrite, runs

CONFIGS = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'configs', 'UCAE')


def write(tmp_path, text):
    path = tmp_path / 'config.txt'
    path.write_text(text, encoding='utf-8')
    return str(path)


def test_native_value_quirks():
    assert parse_value('ex1, ex2') == ['ex1', 'ex2']
    assert parse_value('ex10') == 'ex10'                       # a single value is a scalar
    assert parse_value('1e-4') == '1e-4'                       # stays a string, as in every native repo
    assert parse_value('0.0005') == 0.0005
    assert parse_value('True') is True
    assert parse_value('../../Out/X', preserve_case=True) == '../../Out/X'


def test_checked_in_configs_load():
    paths = glob.glob(os.path.join(CONFIGS, '*', 'config_*_ucae.txt'))
    assert len(paths) >= 4
    for path in paths:
        cfg = with_defaults(load_config(path))
        assert cfg['model'] == 'ucae' and cfg['mode'] in ('train', 'inference')
        assert isinstance(cfg['datasets'], list)
        for key in ('dataset_dir', 'modelpath'):
            assert cfg[key].startswith('../../')               # run from methods/UCAE, like AI-CAE4ALL
        assert cfg['cache_dir'].startswith(('../../', 'D:/'))  # the large cache may lie on another drive


def test_validation_rejects(tmp_path):
    good = 'model ucae\nmode train\ngpu_ids -1\ndataset_dir ../d\ndatasets ex10\nmodelpath m.pth\nlog_file_dir t.log\n'
    validate_config(with_defaults(load_config(write(tmp_path, good))))
    for extra, word in (('learningr 1e-4', 'learningr'), ('latent_dim 100', 'multiple of head_size'),
                        ('datasets 3', 'file stems'), ('spam 1', 'unknown keys'),
                        ('train_ratio 0.8', 'train_ratio'), ('gpu_ids 0, 1', 'one GPU'),
                        ('channels stress_xx, sigma', 'name table')):
        text = '\n'.join(line for line in good.splitlines() if line.split()[0] != extra.split()[0]) + '\n' + extra
        with pytest.raises(ValueError, match=word):
            load_config(write(tmp_path, text))


def test_defaults_cover_every_runtime_key():
    cfg = with_defaults({'datasets': 'ex8'})
    assert cfg['datasets'] == ['ex8'] and set(DEFAULTS) <= set(cfg)


def test_sweep_runs_and_rewrite():
    assert len(runs(2, {})) + len(runs(3, {'latent_dim': 64})) == 8                     # d line, then L line
    assert all(o['latent_dim'] % o.get('head_size', 16) == 0 for _, o in runs(2, {}))
    assert [n for n, _ in runs(4, {'latent_dim': 16})] == ['head8', 'head16']          # d = 16 has no 32-wide head
    assert len(runs(6, {})) == len(GRID[6]) == 4
    text = rewrite('% c\nlatent_dim   128     # d\nseed 0\n', {'latent_dim': 64, 'modelpath': 'x.pth'})
    assert 'latent_dim             64    # d' in text and text.rstrip().endswith('modelpath              x.pth')


def test_sweep_configs_validate(tmp_path):
    base = open(os.path.join(CONFIGS, 'structural', 'config_train_ucae.txt'), encoding='utf-8').read()
    for stage in range(1, SEEDS + 1):
        for name, over in runs(stage, {'learningr': 0.0005, 'latent_dim': 64}, {'encoder_blocks': 4}):
            text = rewrite(base, dict(over, modelpath='x/model.pth', log_file_dir='x/train.log'))
            cfg = with_defaults(load_config(write(tmp_path, text)))
            assert all(cfg[k] == v for k, v in over.items()), name
