# UCAE
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse  # noqa: E402

from general_modules.config_validation import with_defaults  # noqa: E402
from general_modules.load_config import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='UCAE encoder-decoder runtime')
    parser.add_argument('--config', type=str, default='config.txt',
                        help='Path to config file (default: config.txt)')
    args = parser.parse_args()

    print('\n' * 3)
    print("""
    UCAE
    Universal CAE encoder-decoder (stage 1: reconstruction of table A and table B)
    """)

    config = with_defaults(load_config(args.config))
    run_mode = config['mode']

    print('\n' * 2)
    print(f'           Config file   : {args.config}')
    print(f'           Selected Model: {config["model"]}')
    print(f'           Running in    : {run_mode} mode')
    print(f'           gpu_ids       : {config["gpu_ids"]} (-1 = CPU)')
    print('\n' * 2)
    print(f"Current absolute path: {os.path.abspath('.')}")

    if run_mode == 'inference':
        from inference_profiles.reconstruction import run_inference
        run_inference(config, args.config)
    else:
        from training_profiles.single_training import single_worker
        single_worker(config, args.config)


if __name__ == "__main__":
    main()
