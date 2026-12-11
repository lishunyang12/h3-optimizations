"""CPU regression checks for custom-prompt serving and request construction."""
import contextlib
import copy
import importlib.util
import io
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sku_benchmark as b
import sku_inference as inference


class InferenceTests(unittest.TestCase):
    def test_generate_posts_custom_unicode_text_to_video_api(self):
        """Exercise the real curl request, beyond mocked argument construction."""
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                received.append((self.path, body))
                self.send_response(200)
                self.send_header('X-Inference-Time-S', '1.25')
                self.end_headers()
                self.wfile.write(b'test-video-response')

            def log_message(self, *args):
                pass

        server = HTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                prompt = '一只猫在雨中散步。\nA new scene with music.'
                (path / 'prompt.txt').write_text(prompt, encoding='utf-8')
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    inference.main(['generate', '--prompt-file', str(path / 'prompt.txt'),
                                    '--port', str(server.server_port),
                                    '--output', str(path / 'result.mp4')])
                self.assertEqual(received[0][0], '/v1/videos/sync')
                self.assertIn(prompt.encode('utf-8'), received[0][1])
                self.assertNotIn(b.get_case(inference.DEFAULT_CASE)['request']['prompt'].encode(),
                                 received[0][1])
                self.assertEqual((path / 'result.mp4').read_bytes(), b'test-video-response')
                self.assertEqual(json.loads(output.getvalue())['server_seconds'], 1.25)
        finally:
            server.shutdown()
            worker.join()
            server.server_close()

    def test_static_calibration_removed_but_adaln_and_benchmark_preserved(self):
        original = b.get_case(inference.DEFAULT_CASE)
        original['environment'][inference.QKV_ENV] = '1'
        index = original['server_args'].index('--cache-config') + 1
        config = json.loads(original['server_args'][index])
        adaln = copy.deepcopy(config)
        for field in ('scale_path', 'scale_binding', 'runtime_checkpoint_revision',
                      'runtime_checkpoint_manifest_path'):
            config['minimax_h3_qkv_transport_' + field] = 'benchmark-only'
        original['server_args'][index] = json.dumps(config)
        snapshot = copy.deepcopy(original)
        with patch.object(b, 'get_case', return_value=original):
            serving = inference.serving_case(inference.DEFAULT_CASE)
        self.assertEqual(original, snapshot)
        self.assertEqual(serving['environment'][inference.QKV_ENV], '0')
        self.assertEqual(json.loads(serving['server_args'][index]), adaln)

    def test_custom_text_and_seed_reach_http_request_unchanged(self):
        for prompt in ('一只猫。', 'A different scene.\n' * 100):
            with self.subTest(prompt_length=len(prompt)), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / 'prompt.txt').write_text(prompt, encoding='utf-8')
                with patch.object(b, 'one_request', return_value={}) as request, contextlib.redirect_stdout(io.StringIO()):
                    inference.main(['generate', '--prompt-file', str(path / 'prompt.txt'),
                                    '--output', str(path / 'result.mp4'), '--seed', '2026'])
                case = request.call_args.args[0]
                self.assertEqual(case['request']['prompt'], prompt)
                self.assertEqual(case['request']['seed'], '2026')
                self.assertEqual(case['request']['num_inference_steps'], '4')

    def test_dry_run_resolves_without_gpu_or_model_loading(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            inference.main(['serve', '--assets', str(b.ROOT / 'configs/sku-assets.example.json'),
                            '--host', '0.0.0.0', '--dry-run'])
        plan = json.loads(output.getvalue())
        self.assertFalse(plan['benchmark'])
        self.assertEqual(plan['environment'][inference.QKV_ENV], '0')
        command = plan['command']
        self.assertEqual(command[command.index('--host') + 1], '0.0.0.0')
        self.assertNotIn(b.get_case(inference.DEFAULT_CASE)['request']['prompt'], str(plan))

    def test_avatar_requests_start_independent_sessions(self):
        sessions = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'prompt.txt').write_text('新的画面', encoding='utf-8')
            (path / 'reference.png').write_bytes(b'image placeholder')
            for _ in range(2):
                with patch.object(b, 'one_request', return_value={}) as request, contextlib.redirect_stdout(io.StringIO()):
                    inference.main(['generate', '--case', '5s-avatar-ref2va-4step',
                                    '--prompt-file', str(path / 'prompt.txt'),
                                    '--reference', str(path / 'reference.png'),
                                    '--output', str(path / 'result.mp4')])
                case = request.call_args.args[0]
                extra = json.loads(case['request']['extra_params'])
                rolling = extra['rolling_continuation']
                self.assertEqual(rolling['ordinal'], 0)
                sessions.append(rolling['session'])
                self.assertNotIn('capture_quality_latents', extra)
                self.assertEqual(request.call_args.args[3]['paths']['reference'], str(path / 'reference.png'))
            self.assertNotEqual(*sessions)

    def test_container_help_needs_no_models_or_gpu_dependencies(self):
        for command, option in [('serve', '--dry-run'), ('generate', '--prompt-file'),
                                ('run', '--cases'), ('download', '--case'), ('caches', '--case')]:
            with self.subTest(command=command):
                result = subprocess.run([sys.executable, str(b.ROOT / 'docker/SM120/container.py'),
                                         command, '--help'], capture_output=True, text=True, check=True)
                self.assertIn(option, result.stdout)

    def test_container_run_resolves_only_selected_model_assets(self):
        spec = importlib.util.spec_from_file_location('h3_container', b.ROOT / 'docker/SM120/container.py')
        container = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(container)
        case = inference.DEFAULT_CASE
        model = {'model': '/models/fasth3-assets/MiniMax-H3/FL2VA',
                 'adapter': '/models/fasth3-assets/adapter.safetensors'}
        with (patch.object(sys, 'argv', ['container.py', 'run', '--cases', case, '--dry-run']),
              patch.object(container, 'model_assets', return_value=model) as assets,
              patch.object(Path, 'write_text') as write,
              patch.object(os, 'execv') as launch):
            container.main()
        assets.assert_called_once_with(1)
        payload = json.loads(write.call_args.args[0])
        self.assertEqual(set(payload), {case})
        self.assertEqual(payload[case]['model'], model['model'])
        self.assertEqual(payload[case]['adaln'], '/models/fasth3-adaln.safetensors')
        argv = launch.call_args.args[1]
        self.assertEqual(argv[argv.index('--cases') + 1], case)
        self.assertIn('--dry-run', argv)


if __name__ == '__main__':
    unittest.main()
