import typing

from argparse import ArgumentParser, BooleanOptionalAction
import os

import torch
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from core.pretrain import pretrain
from core.train import train
from core.test import test
from config.base import BaseConfig


def build_parser():
    """Build the CLI parser (+ one flag per int/float/str/bool field of
    BaseConfig.__init__) and return (parser, config_args).

    Bool fields use BooleanOptionalAction (--flag / --no-flag) with default None,
    so "not passed" (None) is distinguishable from an explicit False. A plain
    `type=bool` would make any non-empty string (e.g. "False") truthy, which is
    why CLI bool overrides used to be silently ignored.
    """
    parser = ArgumentParser("AlphaZero implemented efficiently using Ray.")
    parser.add_argument('--env', type=str)
    parser.add_argument('--results_dir', default='results')
    parser.add_argument('--opr', default='train,test', type=str)
    parser.add_argument('--num_rollout_workers', default=4, type=int)
    parser.add_argument('--num_cpus', default=8, type=float)
    parser.add_argument('--num_gpus', default=0, type=float)
    parser.add_argument('--num_cpus_per_worker', default=1, type=float)
    parser.add_argument('--num_gpus_per_worker', default=0, type=float)
    parser.add_argument('--num_test_episodes', default=200, type=float)
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--device_workers', default='cuda', type=str)
    parser.add_argument('--device_trainer', default='cuda', type=str)
    parser.add_argument('--amp', action='store_true')

    config_args = []  # config.base.BaseConfig constructor parameters, as CLI overrides
    for arg, type_hint in typing.get_type_hints(BaseConfig.__init__).items():
        if type_hint not in [int, float, str, bool]:
            continue
        if type_hint is bool:
            parser.add_argument(f'--{arg}', default=None, required=False, action=BooleanOptionalAction)
        else:
            parser.add_argument(f'--{arg}', default=None, required=False, type=type_hint)
        config_args.append(arg)
    return parser, config_args


if __name__ == '__main__':
    print("Go!")
    parser, config_args = build_parser()
    args = parser.parse_args()

    # CPU fallback: the defaults request 'cuda', but fall back gracefully on a
    # machine without a GPU (and disable AMP, which is bf16/cuda-oriented here).
    if not torch.cuda.is_available():
        for dev_attr in ('device_workers', 'device_trainer'):
            if getattr(args, dev_attr) == 'cuda':
                setattr(args, dev_attr, 'cpu')
        if args.amp:
            print('CUDA unavailable: disabling AMP.')
            args.amp = False

    if args.env.lower() == 'cartpole':
        from config.cartpole import Config
    else:
        raise ValueError

    config = Config(env_seed=args.env_seed)  # Apply set BaseConfig arguments
    for arg in config_args:
        arg_val = getattr(args, arg)
        if arg_val is not None:
            setattr(config, arg, arg_val)
            print(f'Overwriting "{arg}" config entry with {arg_val}')

    sub_dir = datetime.now().strftime("%d%m%Y_%H%M")
    sub_dir = f'{args.env.lower()}_{sub_dir}'
    log_dir = os.path.join(args.results_dir, sub_dir)
    summary_writer = SummaryWriter(log_dir, flush_secs=10)

    model = config.create_model(args.device_trainer, args.amp)  # Create (and load) model
    if args.model_path is not None:
        model.load_state_dict(torch.load(args.model_path, weights_only=False))

    opr_lst = args.opr.split(',')
    for opr in opr_lst:
        if opr == 'train':
            train(args, config, model, summary_writer, log_dir)
        elif opr == 'test':
            test(args, config, model, log_dir)
        elif opr == 'pretrain':
            pretrain(args, config, model, summary_writer, log_dir)

    print("Finished")
