import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evolveengine.v3_level3_build import BuildError
from evolveengine.v3_level3_deploy import FP8_256K, FP8_SAFETENSORS, ServiceSpec, launch_args


class FP8AssetContractTests(unittest.TestCase):
    def spec(self, root, *, files=None, profile=FP8_256K, model_format=FP8_SAFETENSORS):
        entries = files or ('chat_template.jinja', 'tokenizer.json', 'config.json',
                            'generation_config.json', 'model.safetensors')
        pins = []
        for name in entries:
            data = name.encode()
            (root / name).write_bytes(data)
            pins.append((name, hashlib.sha256(data).hexdigest()))
        return ServiceSpec('test', 'test', root.resolve(), tuple(pins), None, None, '', profile, model_format)

    def test_single_safetensors_model_and_launch_are_bound_to_fp8_profile(self):
        with TemporaryDirectory() as root:
            spec = self.spec(Path(root))
            self.assertIn('model.safetensors', spec.recheck_model())
            argv = launch_args(spec)
            self.assertEqual(argv[argv.index('--model-path')+1], '/model')
            self.assertEqual(argv[argv.index('--context-length')+1], '262144')
            self.assertEqual(argv[argv.index('--kv-cache-dtype')+1], 'bf16')
            self.assertNotIn('--speculative-algorithm', argv)
            (spec.model_dir / 'generation_config.json').write_text('{}')
            with self.assertRaisesRegex(BuildError, 'hash mismatch'):
                spec.recheck_model()

    def test_fp8_profile_cannot_use_other_model_formats_or_fallback(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(BuildError, 'registered together'):
                launch_args(self.spec(Path(root), profile='diagnostic_eager'))
            with self.assertRaisesRegex(BuildError, 'registered together'):
                launch_args(self.spec(Path(root), model_format='bf16_safetensors'))


if __name__ == '__main__':
    unittest.main()
