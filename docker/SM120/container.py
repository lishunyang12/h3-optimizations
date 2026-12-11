#!/usr/bin/env python3
"""Two-workload container entry point. Downloads and cache preparation are explicit."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CASES = ('5s-avatar-ref2va-4step', '15s-4step-mxfp8-sage-nvfp4')
RUNTIMES = ('/opt/h3-runtime-avatar5', '/opt/h3-runtime-15s')
DIRECTORIES = ('avatar-assets', 'fasth3-assets')
MODELS = Path('/models')
ADALN = ('guide-adaln.safetensors', 'fasth3-adaln.safetensors')


def run(*args, env=None):
    subprocess.run([str(x) for x in args], check=True, env=env, cwd=ROOT)


def model_assets(index):
    path = MODELS / DIRECTORIES[index] / 'model-assets.json'
    return json.loads(path.read_text())


def benchmark_assets(index, python):
    return dict(model_assets(index), runtime=RUNTIMES[index], python=python,
                cuda='/opt/h3-cuda/nvidia/cu13', adaln=str(MODELS / ADALN[index]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('check', 'download', 'caches', 'run', 'serve', 'generate', 'exec'))
    p.add_argument('args', nargs=argparse.REMAINDER)
    a = p.parse_args()
    py = sys.executable
    if a.command == 'generate':
        os.execv(py, [py, str(ROOT / 'scripts/sku_inference.py'), 'generate', *a.args])
    if a.command == 'serve':
        if '--help' in a.args or '-h' in a.args:
            os.execv(py, [py, str(ROOT / 'scripts/sku_inference.py'), 'serve', '--help'])
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument('--case', choices=CASES, default=CASES[1])
        selected, remaining = options.parse_known_args(a.args)
        index = CASES.index(selected.case)
        path = Path('/tmp/h3-serving-assets.json')
        path.write_text(json.dumps(benchmark_assets(index, py), indent=2) + '\n')
        os.execv(py, [py, str(ROOT / 'scripts/sku_inference.py'), 'serve',
                     '--case', selected.case, '--assets', str(path), *remaining])
    if a.command == 'exec':
        if not a.args:
            p.error('exec requires a command')
        os.execvp(a.args[0], a.args)
    if a.command == 'check':
        sys.path.insert(0, str(ROOT / 'scripts'))
        from sku_benchmark import get_case
        for name in CASES:
            case = get_case(name)
            for package, expected in case['dependencies'].items():
                actual = importlib.metadata.version(package)
                if actual != expected:
                    raise RuntimeError(f'{package}: {actual} != {expected}')
        import torch
        import torchvision
        import diffusers
        import comfy_kitchen
        run('/opt/h3-cuda/nvidia/cu13/bin/nvcc', '--version')
        run(py, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_sku*.py')
        run(py, 'scripts/export_pro5000_reference.py', '--check')
        run(py, 'scripts/export_sku_tradeoffs.py', '--check')
        for runtime in RUNTIMES:
            env = dict(os.environ, PYTHONPATH=':'.join([runtime, str(ROOT / 'flashinfer'),
                       str(ROOT / 'fastvideo-kernel/python')]), VLLM_PLUGINS='', VLLM_USE_DEEP_GEMM='0')
            result = subprocess.run([py, str(Path(py).parent / 'vllm'), 'serve', '--omni', '--help'],
                                    env=env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            print(f'Runtime CLI import passed: {runtime}', flush=True)
        print('CPU/package checks passed; no GPU inference was performed.', flush=True)
        return
    if a.command in ('download', 'caches'):
        options = argparse.ArgumentParser(prog=f'{p.prog} {a.command}')
        options.add_argument('--case', choices=CASES, help='Prepare a single workload')
        selected = options.parse_args(a.args)
        indices = (CASES.index(selected.case),) if selected.case else range(len(CASES))
        for index in indices:
            if a.command == 'download':
                run(py, 'scripts/sku_models.py', '--case', CASES[index], '--download',
                    '--output', MODELS / DIRECTORIES[index])
                continue
            assets = model_assets(index)
            env = dict(os.environ, PYTHONPATH=RUNTIMES[index])
            if index == 0:
                run(py, 'scripts/sku_adaln.py', '--runtime', RUNTIMES[index],
                    '--transformer-path', Path(assets['model']) / 'transformer',
                    '--output', MODELS / ADALN[index], env=env)
            else:
                run(py, 'reference-runtime/tools/minimax_h3/build_adaln_cache.py',
                    '--transformer-path', Path(assets['model']) / 'transformer',
                    '--model-variant', 'fl2va', '--mode', 't2va',
                    '--fasth3-adapter', assets['adapter'],
                    '--base-schedule', '0.999', '0.749', '0.5', '0.25', '0.0',
                    '--flow-shift', '12', '--audio-flow-shift', '3',
                    '--output', MODELS / ADALN[index], env=env)
        return
    if '--help' in a.args or '-h' in a.args:
        os.execv(py, [py, str(ROOT / 'scripts/sku_benchmark.py'), 'suite', '--help'])
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--cases', default='main')
    selected, remaining = options.parse_known_args(a.args)
    names = CASES if selected.cases == 'main' else selected.cases.split(',')
    if any(name not in CASES for name in names):
        p.error(f'--cases must be main or a comma-separated list of {", ".join(CASES)}')
    assets = {name: benchmark_assets(CASES.index(name), py) for name in names}
    path = Path('/tmp/h3-container-assets.json')
    path.write_text(json.dumps(assets, indent=2) + '\n')
    os.execv(py, [py, str(ROOT / 'scripts/sku_benchmark.py'), 'suite', '--cases', selected.cases,
                 '--assets', str(path), *remaining])


if __name__ == '__main__':
    main()
