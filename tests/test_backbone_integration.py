"""CPU regression checks for the combined image/video pruning stack.

Run in the corresponding model environment (transformers 4.31 or 4.49):
    python3 -m unittest discover -s tests -p test_backbone_integration.py -v
No checkpoints, datasets, GPU, or network access are required.
"""

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaModel

from llava.model.language_model import llama_model_diff as pruning
from llava.model.language_model.backbone_diff_common import (
    build_backbone_prune_schedule,
    get_all_diff_backbone_specs,
    resolve_backbone_spec,
)


ROOT = Path(__file__).resolve().parents[1]


def tiny_model(patched=False, schedule=None, reference=None):
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64, attention_dropout=0.0,
    )
    config._attn_implementation = 'eager'
    model = (LlamaModel(config) if patched else pruning.LlamaModelFastVDiff(config)).eval()
    configure = pruning.patch_llama_like_model_fastv_diff if patched else pruning.configure_llama_fastv_diff
    configure(
        model, fastv_k=1, sys_len=2, image_len=6, rope_table_len=64,
        rope_positions_after_prune='absolute',
        fastv_prune_schedule=schedule or [(1, 4), (2, 2)],
        fastv_prune_schedule_ref_image_len=reference,
    )
    return model


class BackboneRegistryTests(unittest.TestCase):
    def test_image_and_video_presets_coexist(self):
        specs = get_all_diff_backbone_specs()
        expected = {
            'Video-LLaVA-7B': 'video-llava-7b',
            'llava-v1.6-34b-hf': 'llava-1.6-34b',
            'cambrian-13b': 'cambrian-1-13b',
            'convllava-7b': 'convllava-7b',
            'qwen2.5-vl-7b-instruct': 'qwen2.5-vl-7b',
            'llava-onevision-qwen2-7b-ov-hf': 'llava-onevision-7b',
        }
        for model, name in expected.items():
            with self.subTest(model=model):
                self.assertEqual(resolve_backbone_spec(model, specs).name, name)

    def test_video_budget_and_shell_schedule_agree(self):
        spec = resolve_backbone_spec('Video-LLaVA-7B', get_all_diff_backbone_specs())
        for keep, schedule in spec.prune_schedules.items():
            with self.subTest(keep=keep):
                shell = subprocess.check_output(
                    ['bash', '-c', 'source "$1"; videollava_prune_schedule "$2"',
                     'check', str(ROOT / 'scripts/eval_diff/video/common.sh'), str(keep)],
                    text=True,
                ).strip()
                self.assertEqual(shell, ','.join(f'{layer}:{count}' for layer, count in schedule))
                self.assertEqual(build_backbone_prune_schedule(spec, keep), list(schedule))
                (l1, n1), (l2, n2), (l3, n3) = schedule
                average = (l1 * 2048 + (l2-l1) * n1 + (l3-l2) * n2 + (32-l3) * n3) / 32
                self.assertLess(abs(average - keep), 6)

    def test_llava16_checkpoint_format_and_grid(self):
        from llava.model.builder_diff import _apply_llava16_fixed_grid, _validate_external_backbone_checkpoint
        spec = resolve_backbone_spec('llava-v1.6-34b-hf', get_all_diff_backbone_specs())
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'config.json'
            config.write_text(json.dumps({'model_type': 'llava'}))
            with self.assertRaises(RuntimeError):
                _validate_external_backbone_checkpoint(spec, directory)
            config.write_text(json.dumps({'model_type': 'llava_next'}))
            _validate_external_backbone_checkpoint(spec, directory)
        model = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(patch_size=14)))
        processor = SimpleNamespace(image_processor=SimpleNamespace(image_grid_pinpoints=[]))
        with mock.patch.dict(os.environ, {'LLAVA16_IMAGE_GRID_PINPOINTS': ''}):
            _apply_llava16_fixed_grid(model, processor)
        self.assertEqual(model.config.image_grid_pinpoints, [[336, 336]])
        self.assertEqual(processor.image_processor.image_grid_pinpoints, [[336, 336]])
        self.assertEqual(processor.patch_size, 14)


class PruningForwardTests(unittest.TestCase):
    @torch.no_grad()
    def test_native_and_patched_decoders_prune_without_cache(self):
        for patched in (False, True):
            with self.subTest(patched=patched):
                model = tiny_model(patched=patched)
                output = model(input_ids=torch.arange(12).view(1, -1), use_cache=False)
                self.assertEqual(tuple(output.last_hidden_state.shape), (1, 8, 16))
                self.assertTrue(torch.isfinite(output.last_hidden_state).all())
                self.assertIsNone(output.attentions)

    @torch.no_grad()
    def test_disabling_pruning_preserves_base_forward(self):
        model = tiny_model(patched=True)
        reference = LlamaModel(model.config).eval()
        reference.load_state_dict(model.state_dict())
        model.use_fast_v = False
        ids = torch.arange(12).view(1, -1)
        actual = model(input_ids=ids, use_cache=False).last_hidden_state
        expected = reference(input_ids=ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(actual, expected)

    @torch.no_grad()
    def test_new_samples_do_not_reuse_cambrian_frozen_layout(self):
        model = tiny_model()
        for length in (12, 15, 12):
            output = model(input_ids=torch.arange(length).view(1, -1), use_cache=False)
            self.assertEqual(output.last_hidden_state.shape[1], length - 4)
            self.assertFalse(getattr(model, '_fastv_prefill_done', False))
            self.assertFalse(getattr(model, '_fastv_layer_keeps', {}))

    @torch.no_grad()
    def test_anyres_reference_schedule_scales_to_runtime_span(self):
        model = tiny_model(schedule=[(1, 3)], reference=6)
        model._fastv_runtime_n_image = 12
        output = model(input_ids=torch.arange(18).view(1, -1), use_cache=False)
        self.assertEqual(output.last_hidden_state.shape[1], 12)

    @torch.no_grad()
    def test_cambrian_keeps_newlines_and_question_tokens(self):
        model = tiny_model(schedule=[(1, 2)])
        model.config.image_token_len = 4
        model.config.image_position = 2
        model.config.connector_only = True
        model.vision_sampler_layers = torch.nn.ModuleList([])
        output = model(
            input_ids=torch.arange(12).view(1, -1), use_cache=False,
            vision_tower_aux_feature_list=[], final_vision_feature_size=[(2, 2)],
        )
        # Two system + two selected patches + two newlines + four question tokens.
        self.assertEqual(output.last_hidden_state.shape[1], 10)
        self.assertEqual(model._fastv_last_kept_patch_tokens, 2)
        self.assertEqual(model._fastv_last_kept_aux_visual_tokens, 2)

    def test_subset_sva_updates_only_surviving_patches(self):
        class Sampler(torch.nn.Module):
            def forward(self, queries, *args):
                return queries + 10
        model = SimpleNamespace(
            config=SimpleNamespace(connector_only=False, image_token_len=6,
                                   start_of_vision_sampler_layers=1, stride_of_vision_sampler_layers=1),
            vision_sampler_layers=[Sampler()],
        )
        hidden = torch.arange(24, dtype=torch.float32).view(1, 6, 4)
        actual, valid = pruning._apply_cambrian_subset_sva_after_layer(
            model, 1, hidden, [], [], [(2, 3)], None, 1,
            torch.tensor([0, 5]), torch.tensor([0, 2]),
        )
        expected = hidden.clone()
        expected[:, [1, 3]] += 10
        self.assertTrue(valid)
        torch.testing.assert_close(actual, expected)

    def test_gravity_correction_retains_multimodal_rope_support(self):
        model = SimpleNamespace(config=SimpleNamespace(rope_scaling={'mrope_section': [1, 1, 2]}))
        cos = torch.ones(3, 1, 5, 8)
        sin = torch.zeros_like(cos)
        kernel = pruning._fastv_rope_gravity_kernel((cos, sin), model)
        self.assertEqual(tuple(kernel.shape), (5, 5))
        self.assertTrue(torch.isfinite(kernel).all())

    @torch.no_grad()
    def test_gravity_scoring_works_with_legacy_and_current_rotary_apis(self):
        model = tiny_model(patched=True)
        with mock.patch.object(pruning, '_FASTV_GRAVITY_CORRECTION', True):
            output = model(input_ids=torch.arange(12).view(1, -1), use_cache=False)
        self.assertEqual(output.last_hidden_state.shape[1], 8)
        self.assertTrue(torch.isfinite(output.last_hidden_state).all())


class CambrianGenerationTests(unittest.TestCase):
    def test_generate_resets_frozen_layout_for_each_sample(self):
        class ToyCambrian(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = tiny_model(schedule=[(1, 2)])
                self.config = self.model.config
                self.config.image_token_len = 4
                self.config.image_position = 2
                self.config.connector_only = True
                self.config.eos_token_id = None
                self.config.pad_token_id = None
                self.model.vision_sampler_layers = torch.nn.ModuleList([])
                self.lm_head = torch.nn.Linear(16, 32, bias=False)
                torch.nn.init.zeros_(self.lm_head.weight)

            def get_model(self):
                return self.model

            def generate(self, inputs, **kwargs):
                return inputs

            def prepare_inputs_labels_for_multimodal(self, inputs, *args, **kwargs):
                # Replace one image placeholder with a six-token 2x(2+1) grid.
                length = inputs.shape[1] + 5
                embeds = self.model.embed_tokens(torch.zeros(1, length, dtype=torch.long))
                return None, None, None, None, embeds, None, [], [], [(2, 2)], None

        model = ToyCambrian()
        pruning.patch_cambrian_generate_for_fastv(model)
        for question in ([1, 2, -200, 3, 4], [1, 2, -200, 5, 6, 7, 8]):
            ids = torch.tensor([question])
            output = model.generate(ids, images=[torch.zeros(1)], max_new_tokens=2)
            self.assertEqual(output.shape[1], len(question) + 2)
            torch.testing.assert_close(output[:, :len(question)], ids)
            self.assertTrue(model.model._fastv_prefill_done)
            self.assertEqual(model.model._fastv_len_before_prune[1], len(question) + 5)


class ScriptDispatchTests(unittest.TestCase):
    def test_existing_methods_and_grouped_gpus_dispatch_valid_arguments(self):
        methods = {
            'hf': {'diff': 'hf_diff', 'fastv_baseline': 'hf_fastv_baseline',
                   'sparsevlm': 'hf_sparsevlm', 'sparsevlm_plus': 'hf_sparsevlm_plus',
                   'vispruner': 'hf_vispruner'},
            'native': {'diff': 'diff', 'sparsevlm': 'sparsevlm',
                       'sparsevlm_plus': 'sparsevlm_plus', 'pdrop': 'pdrop'},
        }
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            images = temp / 'images'
            images.mkdir()
            questions = temp / 'questions.jsonl'
            questions.write_text('{"question_id":"1","image":"unused.png","text":"test"}\n')
            executable = temp / 'python'
            executable.write_text(
                '#!' + sys.executable + '\n'
                'import json,os,pathlib,sys\n'
                'args=sys.argv[1:]\n'
                'pathlib.Path(os.environ["INTEGRATION_CAPTURE"]).write_text(json.dumps({"args":args,"gpu":os.environ.get("CUDA_VISIBLE_DEVICES")}))\n'
                'pathlib.Path(args[args.index("--answers-file")+1]).write_text("{}\\n")\n'
            )
            executable.chmod(0o755)
            for runner, entries in methods.items():
                for method, suffix in entries.items():
                    with self.subTest(runner=runner, method=method):
                        capture = temp / 'capture.json'
                        env = dict(os.environ, PATH=str(temp) + os.pathsep + os.environ['PATH'])
                        env.update(
                            MODEL_PATH='checkpoints/test-model', DATASET_DIR=str(temp),
                            QUESTION_FILE=str(questions), IMAGE_FOLDER=str(images),
                            OUTPUT_DIR=str(temp / f'{runner}-{method}'), NUM_GPUS='1',
                            GPU_IDS='0+1' if runner == 'hf' else '0', DEVICE_MAP='auto',
                            BASELINE_METHOD=method, KEEP_TOKENS_AVG='64',
                            FASTV_PRUNE_SCHEDULE='1:4,2:2',
                            INTEGRATION_CAPTURE=str(capture),
                        )
                        result = subprocess.run(
                            ['bash', str(ROOT / f'scripts/eval_diff/{runner}_jsonl_parallel.sh')],
                            env=env, cwd=ROOT, capture_output=True, text=True,
                        )
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        invocation = json.loads(capture.read_text())
                        args = invocation['args']
                        module = f'llava.eval.model_vqa_loader_{suffix}'
                        self.assertEqual(args[:2], ['-m', module])
                        self.assertEqual(invocation['gpu'], '0,1' if runner == 'hf' else '0')
                        source = ROOT / (module.replace('.', '/') + '.py')
                        allowed = set()
                        for node in ast.walk(ast.parse(source.read_text())):
                            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
                                allowed.update(arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
                        flags = {arg for arg in args[2:] if arg.startswith('--')}
                        self.assertFalse(flags - allowed, f'{module}: unknown arguments {flags - allowed}')
                        self.assertEqual(args.count('--fastv-k'), 1 if method in ('diff', 'fastv_baseline') else 0)


if __name__ == '__main__':
    unittest.main()
