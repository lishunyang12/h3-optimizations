#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Serve the optimized SM120 runtime and generate with user-supplied text."""
import argparse
import copy
import json
import os
from pathlib import Path
import uuid

import sku_benchmark as benchmark

DEFAULT_CASE = '15s-4step-mxfp8-sage-nvfp4'
QKV_ENV = 'VLLM_OMNI_FLASHINFER_ULYSSES_QKV_E4M3_TRANSPORT'


def serving_case(name):
    """Keep prompt-independent optimizations, excluding static QKV calibration.

    Never bypass the runtime's calibration checks: the scales are not valid for
    arbitrary text. BF16 QKV transport is the existing uncalibrated path.
    """
    case = copy.deepcopy(benchmark.get_case(name))
    case['environment'][QKV_ENV] = '0'
    argv = case['server_args']
    if '--cache-config' in argv:
        index = argv.index('--cache-config') + 1
        config = json.loads(argv[index])
        config = {k: v for k, v in config.items()
                  if not k.startswith('minimax_h3_qkv_transport_')}
        argv[index] = json.dumps(config)
    return case


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('serve', help='Start a persistent server for custom prompts')
    serve.add_argument('--assets', required=True)
    serve.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--output', default='/tmp/h3-inference')
    serve.add_argument('--dry-run', action='store_true')
    generate = commands.add_parser('generate', help='Submit a UTF-8 prompt to a running server')
    generate.add_argument('--prompt-file', required=True)
    generate.add_argument('--output', required=True)
    generate.add_argument('--seed', type=int)
    generate.add_argument('--reference', help='Reference image for the avatar case')
    for command in (serve, generate):
        command.add_argument('--case', default=DEFAULT_CASE,
                             choices=tuple(benchmark.load(benchmark.CATALOG)['cases']))
        command.add_argument('--port', type=int, default=18126)
    args = p.parse_args(argv)
    case = serving_case(args.case)
    if args.command == 'generate':
        prompt = Path(args.prompt_file).read_text(encoding='utf-8')
        if not prompt.strip():
            p.error('--prompt-file must contain non-empty text')
        case['request'] = dict(case['request'], prompt=prompt)
        extra = json.loads(case['request'].get('extra_params', '{}'))
        if 'rolling_continuation' in extra:
            extra['rolling_continuation'] = dict(
                extra['rolling_continuation'], session=uuid.uuid4().hex, ordinal=0)
        for key in ('capture_quality_pcm', 'capture_quality_latents'):
            extra.pop(key, None)
        case['request']['extra_params'] = json.dumps(extra)
        if args.seed is not None:
            case['request']['seed'] = str(args.seed)
        paths = {}
        if case.get('reference_asset'):
            if not args.reference:
                p.error('the avatar case requires --reference')
            paths['reference'] = str(Path(args.reference).resolve(strict=True))
        elif args.reference:
            p.error('--reference is only supported by the avatar case')
        output = Path(args.output).resolve()
        if output.exists() or output.with_suffix('.headers').exists():
            p.error('output video or headers already exist; choose a new --output')
        output.parent.mkdir(parents=True, exist_ok=True)
        result = benchmark.one_request(case, f'http://127.0.0.1:{args.port}', output, {'paths': paths})
        print(json.dumps(dict(result, output=str(output), benchmark=False), indent=2))
        return

    selected = args.gpus.split(',')
    expected = int(case['server_args'][case['server_args'].index('--num-gpus') + 1])
    if len(selected) != expected or len(set(selected)) != expected or any(not x for x in selected):
        p.error(f'this profile requires {expected} distinct GPUs')
    assets = benchmark.load(args.assets)
    assets = assets.get(args.case, assets)
    out = Path(args.output).resolve()
    resolved = benchmark.resolve_case(case, assets, out, args.gpus, args.port)
    command = resolved['command']
    command[command.index('--host') + 1] = args.host
    if args.dry_run:
        print(json.dumps(dict(case=args.case, benchmark=False, **resolved), indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    if resolved['server_config'] is not None:
        benchmark.save(out / 'server-config.json', resolved['server_config'])
    for value in resolved['environment'].values():
        if value.startswith(str(out) + '/'):
            Path(value).mkdir(parents=True, exist_ok=True)
    benchmark.save(out / 'launch.json', dict(case=args.case, benchmark=False, **resolved))
    print('Custom-prompt server: static E4M3 QKV transport disabled. '
          'Model, schedule, GPU and media-shape constraints still apply.', flush=True)
    os.chdir(resolved['paths']['runtime'])
    os.execvpe(command[0], command, resolved['environment'])


if __name__ == '__main__':
    main()
