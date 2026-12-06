import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import Mock, patch
from verifier import Verifier, ThinkPRMAdapter, aggregate
from verifier.core import select_answer


def fake_torch():
    torch = Mock()
    torch.cuda.is_available.return_value = True
    torch.cuda.device_count.return_value = 1
    torch.cuda.get_device_properties.return_value = SimpleNamespace(total_memory=24 * 1024 ** 3)
    return torch


class OfficialStub:
    def __init__(self):
        self.calls = 0

    def predict_correctness_batch(self, questions, steps):
        self.calls += 1
        assert 'A) 1' in questions[0]
        return [dict(prefix_score=s, step_labels=[[1]], outputs=['verification']) for s in (0.4, 0.4, 0.7)]


class NoDiskCacheTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        # Tests opt into temporary cache files without writing model stubs to the project cache.
        self.cache_defaults = patch('verifier.config.DEFAULT_CACHE_PATH', None)
        self.cache_defaults.start()
        self.addCleanup(self.cache_defaults.stop)


class VerifierTests(NoDiskCacheTests):
    def test_selection_and_cache(self):
        question = dict(question='Question', options={'A': '1', 'B': '2'})
        paths = [dict(path_id=str(i), reasoning='A step.', answer=a) for i, a in enumerate(['A', 'A', 'B'])]
        model = OfficialStub()
        with tempfile.TemporaryDirectory() as directory:
            config = {'cache_path': str(Path(directory) / 'scores.jsonl')}
            result = Verifier(config, adapter=ThinkPRMAdapter(model)).verify(question, paths)
            self.assertEqual(result['answer'], 'A')
            self.assertIsNone(result['aggregation_method'])
            self.assertAlmostEqual(result['confidence']['top1_share'], 0.8 / 1.5)
            config['selection'] = {'method': 'best_of_n'}
            result = Verifier(config).verify(question, paths)
            self.assertEqual(result['answer'], 'B')
            self.assertAlmostEqual(result['confidence']['top1_share'], 0.7)
            self.assertAlmostEqual(result['confidence']['margin'], 0.3)
            self.assertTrue(result['cache_hit'])
            self.assertEqual(model.calls, 1)
            self.assertIsNone(result['path_scores'][0]['step_scores'])

    def test_aggregation(self):
        self.assertAlmostEqual(aggregate([0.91, 0.23, 0.87], 'product'), 0.182091)
        self.assertEqual(aggregate([1, 0, 1], 'min'), 0)
        self.assertEqual(aggregate([1, 0, 1], 'geometric_mean'), 0)
        self.assertAlmostEqual(aggregate([0.25, 1], 'geometric_mean'), 0.5)

    def test_thinkprm_rejects_step_aggregation_before_loading(self):
        from unittest.mock import Mock
        for method in ('product', 'min', 'mean', 'last', 'geometric_mean'):
            with self.subTest(method=method):
                model = Mock()
                with self.assertRaisesRegex(ValueError, 'ThinkPRM 只支持路径级评分'):
                    Verifier({'scoring': {'aggregation': method}}, adapter=ThinkPRMAdapter(model))
                model.predict_correctness_batch.assert_not_called()

    def test_generic_step_adapter_keeps_aggregation_interface(self):
        from verifier import VerificationResult
        class StepAdapter:
            score_level = 'step'

            def score_batch(self, question, paths):
                return [VerificationResult(path_id=p['path_id'], steps=p['steps'],
                                           step_scores=[0.8, 0.5]) for p in paths]
        paths = [dict(path_id='0', reasoning='First.\n\nSecond.', answer='A')]
        result = Verifier({'scoring': {'aggregation': 'product'}}, adapter=StepAdapter()).verify(
            {'question': 'Q'}, paths)
        self.assertAlmostEqual(result['path_scores'][0]['path_score'], 0.4)
        self.assertEqual(result['aggregation_method'], 'product')

    def test_empty(self):
        result = Verifier().verify({'question': 'Q'}, [])
        self.assertIsNone(result['answer'])
        self.assertEqual(result['status'], 'no_valid_path')

    def test_failed_scores_preserve_evidence_and_cache(self):
        import json
        from unittest.mock import Mock
        outputs = [dict(prefix_score=s, outputs=['verification'], step_labels=[[1]])
                   for s in (-1, None, float('nan'), 'bad', 0.0, 0.7)] + [{}]
        model = Mock()
        model.predict_correctness_batch.return_value = outputs
        paths = [dict(path_id=str(i), reasoning='Step.', answer=chr(65 + i))
                 for i in range(len(outputs))]
        with tempfile.TemporaryDirectory() as directory:
            config = {'cache_path': str(Path(directory) / 'cache.jsonl')}
            first = Verifier(config, adapter=ThinkPRMAdapter(model)).verify({'question': 'Q'}, paths)
            second = Verifier(config).verify({'question': 'Q'}, paths)
            record = json.loads(Path(config['cache_path']).read_text())
        model.predict_correctness_batch.assert_called_once()
        self.assertEqual(record['identity']['version'], 1)
        self.assertEqual(first['answer'], 'F')
        self.assertEqual(first['status'], 'ok')
        for i in (0, 1, 2, 3, 6):
            self.assertEqual(first['path_scores'][i]['status'], 'invalid_score')
            self.assertIsNone(first['path_scores'][i]['path_score'])
            self.assertTrue(first['path_scores'][i]['failure_reason'])
            self.assertEqual(record['results'][i]['status'], 'invalid_score')
        self.assertEqual(first['path_scores'][0]['verification_cot'], ['verification'])
        self.assertEqual(first['path_scores'][0]['step_labels'], [[1]])
        self.assertEqual(first['path_scores'][4]['status'], 'ok')
        self.assertEqual(first['path_scores'][4]['path_score'], 0.0)
        self.assertEqual(first['path_scores'], second['path_scores'])
        self.assertTrue(second['cache_hit'])

    def test_single_failed_verification_and_zero_score(self):
        from unittest.mock import Mock
        paths = [dict(path_id='0', reasoning='Step.', answer='A')]
        for method in ('weighted_voting', 'best_of_n'):
            with self.subTest(method=method):
                model = Mock()
                model.predict_correctness_batch.return_value = [dict(prefix_score=-1, outputs=['truncated'])]
                config = {'selection': {'method': method}}
                failed = Verifier(config, adapter=ThinkPRMAdapter(model)).verify({'question': 'Q'}, paths)
                model.predict_correctness_batch.assert_called_once()
                self.assertIsNone(failed['answer'])
                self.assertEqual(failed['status'], 'no_valid_path')
                self.assertEqual(failed['confidence'], dict(top1_share=0.0, margin=0.0, max_path_score=0.0))
                model.predict_correctness_batch.return_value = [dict(prefix_score=0.0)]
                zero = Verifier(config, adapter=ThinkPRMAdapter(model)).verify({'question': 'Q'}, paths)
                self.assertEqual(zero['answer'], 'A')
                self.assertEqual(zero['status'], 'no_positive_score')

    def test_best_of_n_confidence(self):
        cases = [
            ([('A', 0.8)] * 100 + [('B', 0.9)], 'B', 0.9, 0.1),
            ([('A', 0.9), ('A', 0.89), ('B', 0.2)], 'A', 0.9, 0.7),
            ([('A', 0.4), ('A', 0.7)], 'A', 0.7, 0.7),
            ([('A', 0.7), ('B', 0.7)], 'A', 0.7, 0.0),
            ([('A', 0.0), ('B', 0.0)], 'A', 0.0, 0.0),
            ([('A', 0.0)], 'A', 0.0, 0.0),
            ([], None, 0.0, 0.0),
            ([(None, 0.9)], None, 0.0, 0.0),
        ]
        for candidates, answer, share, margin in cases:
            with self.subTest(candidates=candidates):
                rows = [dict(answer=a, path_score=s, status='ok') for a, s in candidates]
                rows.append(dict(answer='invalid', path_score=None, status='invalid_score'))
                result = select_answer(rows, 'best_of_n')
                self.assertEqual(result['answer'], answer)
                self.assertAlmostEqual(result['confidence']['top1_share'], share)
                self.assertAlmostEqual(result['confidence']['margin'], margin)

    def test_empty_reasoning_skips_model(self):
        from unittest.mock import Mock
        adapter = Mock(spec=['score_batch'])
        paths = [dict(path_id='0', reasoning=' \n\t ', answer='A')]
        result = Verifier(adapter=adapter).verify({'question': 'Q'}, paths)
        adapter.score_batch.assert_not_called()
        self.assertIsNone(result['answer'])
        row = result['path_scores'][0]
        self.assertEqual(row['status'], 'empty_reasoning')
        self.assertEqual(row['steps'], [])
        self.assertIsNone(row['path_score'])
        # With the default adapter, no local model directory is needed either.
        self.assertIsNone(Verifier().verify({'question': 'Q'}, paths)['answer'])

    def test_mixed_empty_reasoning_and_cache(self):
        class RejectEmptyStub:
            def __init__(self):
                self.calls = 0

            def predict_correctness_batch(self, questions, steps):
                self.calls += 1
                self.asserted_steps = steps
                assert all(steps)
                return [dict(prefix_score=s) for s in (0.4, 0.7)]

        model = RejectEmptyStub()
        paths = [dict(path_id=str(i), reasoning=r, answer=a) for i, (r, a) in enumerate(
            [(' ', 'C'), ('First.', 'A'), ('\n\n', 'D'), ('Last.', 'B'), ('', None)])]
        with tempfile.TemporaryDirectory() as directory:
            config = {'cache_path': str(Path(directory) / 'scores.jsonl')}
            first = Verifier(config, adapter=ThinkPRMAdapter(model)).verify({'question': 'Q'}, paths)
            second = Verifier(config).verify({'question': 'Q'}, paths)
        self.assertEqual(model.calls, 1)
        self.assertEqual(model.asserted_steps, [['First.'], ['Last.']])
        self.assertEqual(first['answer'], 'B')
        self.assertEqual([r['path_id'] for r in first['path_scores']], ['0', '1', '2', '3', '4'])
        self.assertEqual([r['status'] for r in first['path_scores']],
                         ['empty_reasoning', 'ok', 'empty_reasoning', 'ok', 'empty_reasoning'])
        self.assertEqual(first['path_scores'], second['path_scores'])
        self.assertTrue(second['cache_hit'])


class RuntimeAndExperimentTests(NoDiskCacheTests):
    def setUp(self):
        super().setUp()
        self.torch = fake_torch()
        torch_patch = patch.dict(sys.modules, {'torch': self.torch})
        torch_patch.start()
        self.addCleanup(torch_patch.stop)

    def test_local_only(self):
        from verifier.runtime import load_official
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_official({'runtime': {'model_path': str(Path(directory) / 'missing')}})

    def test_runtime_config(self):
        from types import SimpleNamespace
        from verifier.runtime import load_official
        captured = {}
        def factory(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(sampling_params=SimpleNamespace(max_tokens=8192))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}')
            model = load_official({'runtime': {'model_path': directory},
                                   'generation': {'max_new_tokens': 100, 'n_verify': 3, 'temperature': 0.5}}, factory)
            self.assertEqual(captured['n'], 3)
            self.assertEqual(model.sampling_params.max_tokens, 100)

    def test_runtime_single_greedy_defaults(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from verifier.runtime import load_official
        factory = Mock(return_value=SimpleNamespace(sampling_params=SimpleNamespace(max_tokens=8192)))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}')
            load_official({'runtime': {'model_path': directory}}, factory)
        self.assertEqual(factory.call_args.kwargs['n'], 1)
        self.assertEqual(factory.call_args.kwargs['temperature'], 0.0)

    def test_memory_budget_by_model_size_and_override(self):
        from verifier.runtime import load_official
        cases = [
            ('launch/ThinkPRM-1.5B', None, 24, 6 / 24),
            ('launch/ThinkPRM-7B', None, 24, 20 / 24),
            ('launch/ThinkPRM-14B', None, 48, 40 / 48),
            ('launch/ThinkPRM-1.5B', 8, 24, 8 / 24),
            ('custom/ThinkPRM', 5, 24, 5 / 24),
        ]
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}')
            for name, budget, capacity, expected in cases:
                with self.subTest(name=name, budget=budget):
                    self.torch.cuda.get_device_properties.return_value.total_memory = capacity * 1024 ** 3
                    factory = Mock(return_value=SimpleNamespace(sampling_params=SimpleNamespace()))
                    config = {'verifier': {'model': name},
                              'runtime': {'model_path': directory, 'gpu_memory_gb': budget}}
                    load_official(config, factory)
                    self.assertAlmostEqual(factory.call_args.kwargs['gpu_memory_utilization'], expected)

    def test_memory_budget_rejects_invalid_values_before_construction(self):
        from verifier.runtime import load_official
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}')
            for value in (0, -1, True, '6', float('nan'), float('inf'), 25):
                with self.subTest(budget=value):
                    factory = Mock()
                    with self.assertRaisesRegex(ValueError, 'gpu_memory_gb'):
                        load_official({'runtime': {'model_path': directory, 'gpu_memory_gb': value}}, factory)
                    factory.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Unknown ThinkPRM size'):
                load_official({'verifier': {'model': 'custom/model'},
                               'runtime': {'model_path': directory}}, Mock())

    def test_memory_budget_uses_visible_cuda_devices(self):
        from verifier.config import resolve_config
        from verifier.runtime import _gpu_memory_utilization
        config = resolve_config({'runtime': {'tensor_parallel_size': 2}})
        self.torch.cuda.device_count.return_value = 2
        self.assertAlmostEqual(_gpu_memory_utilization(config), 0.25)
        self.assertEqual([call.args[0] for call in self.torch.cuda.get_device_properties.call_args_list], [0, 1])
        self.torch.cuda.get_device_properties.side_effect = [
            SimpleNamespace(total_memory=24 * 1024 ** 3),
            SimpleNamespace(total_memory=48 * 1024 ** 3),
        ]
        with self.assertRaisesRegex(ValueError, 'equal-capacity'):
            _gpu_memory_utilization(config)
        self.torch.cuda.device_count.return_value = 1
        with self.assertRaisesRegex(RuntimeError, 'visible CUDA GPUs'):
            _gpu_memory_utilization(config)
        self.torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'visible CUDA GPUs'):
            _gpu_memory_utilization(resolve_config())
        for parallel in (0, -1, True, 1.5):
            with self.subTest(parallel=parallel), self.assertRaisesRegex(ValueError, 'tensor_parallel_size'):
                _gpu_memory_utilization(resolve_config({'runtime': {'tensor_parallel_size': parallel}}))

    def test_bundled_official_constructor_and_runtime_memory_passthrough(self):
        import os
        from verifier.runtime import load_official
        llm = Mock()
        tokenizer = Mock()
        tokenizer.encode.return_value = [42]
        modules = {
            'numpy': ModuleType('numpy'),
            'transformers': SimpleNamespace(AutoTokenizer=Mock(
                from_pretrained=Mock(return_value=tokenizer))),
            'vllm': SimpleNamespace(LLM=llm, SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs)),
            'logits_processor_zoo': ModuleType('logits_processor_zoo'),
            'logits_processor_zoo.vllm': SimpleNamespace(MultipleChoiceLogitsProcessor=Mock()),
            # Unrelated Harness packages must not be imported by the bundled code.
            'prm': ModuleType('prm'),
            'utils': ModuleType('utils'),
        }
        with patch.dict(sys.modules, modules), patch.dict(os.environ):
            os.environ.pop('HF_HUB_OFFLINE', None)
            os.environ['TRANSFORMERS_OFFLINE'] = '0'
            original_environment = dict(os.environ)
            from verifier.third_party.ThinkPRM.prm import ThinkPRM
            ThinkPRM('local', tensor_parallel_size=1)
            self.assertEqual(llm.call_args.kwargs['gpu_memory_utilization'], 0.8)
            ThinkPRM('local', tensor_parallel_size=1, gpu_memory_utilization=0.3)
            self.assertEqual(llm.call_args.kwargs['gpu_memory_utilization'], 0.3)
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, 'config.json').write_text('{}')
                model = load_official({'runtime': {'model_path': directory}})
                self.assertEqual(dict(os.environ), original_environment)
                modules['transformers'].AutoTokenizer.from_pretrained.assert_called_with(
                    str(Path(directory).resolve()), local_files_only=True)
                llm.side_effect = RuntimeError('Model loading failed')
                with self.assertRaisesRegex(RuntimeError, 'Model loading failed'):
                    load_official({'runtime': {'model_path': directory}})
                self.assertEqual(dict(os.environ), original_environment)
            self.assertEqual(llm.call_args.kwargs['gpu_memory_utilization'], 0.25)
            self.assertEqual(model.sampling_params.max_tokens, 2048)

    def test_bundled_thinkprm_two_stage_decision_tokens_and_truncation(self):
        import json
        import math
        from verifier.__main__ import evaluate
        from verifier.runtime import load_official

        token_map = {' Yes': [101], ' No': [102], 'correct': [201], 'incorrect': [202]}
        tokenizer = Mock()
        tokenizer.eos_token = '<eos>'
        tokenizer.encode.side_effect = lambda text, add_special_tokens=False: token_map.get(text, [999])
        tokenizer.apply_chat_template.side_effect = (
            lambda messages, tokenize=False, add_generation_prompt=True:
            f"<｜User｜>{messages[0]['content']}<｜Assistant｜><think>\n"
        )

        llm_instance = Mock()
        llm_cls = Mock(return_value=llm_instance)
        mc_processor = Mock(return_value='mc_processor')
        modules = {
            # Empty numpy stub ensures score calculation uses stdlib math without numpy runtime methods.
            'numpy': ModuleType('numpy'),
            'transformers': SimpleNamespace(AutoTokenizer=Mock(
                from_pretrained=Mock(return_value=tokenizer))),
            'vllm': SimpleNamespace(LLM=llm_cls, SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs)),
            'logits_processor_zoo': ModuleType('logits_processor_zoo'),
            'logits_processor_zoo.vllm': SimpleNamespace(MultipleChoiceLogitsProcessor=mc_processor),
            'prm': ModuleType('prm'),
            'utils': ModuleType('utils'),
        }

        def lp(val, rank):
            return SimpleNamespace(logprob=val, rank=rank)

        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Path(root, 'config.json').write_text('{}')
            model = load_official({
                'runtime': {'model_path': str(root)},
                'generation': {'max_new_tokens': 128, 'n_verify': 1, 'temperature': 0.0},
            })

            # Stage 1: path 0 stops naturally despite saying " No" mid-thought;
            # path 1 hits max_tokens ('length') mid-thought after saying " Yes";
            # path 2 stops naturally but Stage 2 has missing opposite-token logprobs (formerly IndexError).
            stage1_outputs = [
                SimpleNamespace(
                    prompt_token_ids=[1] * 20,
                    outputs=[SimpleNamespace(
                        text=' No, wait—15% of 200 is 30. \\boxed{correct}\n',
                        token_ids=[10] * 12,
                        finish_reason='stop',
                    )],
                ),
                SimpleNamespace(
                    prompt_token_ids=[1] * 22,
                    outputs=[SimpleNamespace(
                        text=' Yes, step 1 starts fine, let me keep checking forever',
                        token_ids=[10] * 127,
                        finish_reason='length',
                    )],
                ),
                SimpleNamespace(
                    prompt_token_ids=[1] * 18,
                    outputs=[SimpleNamespace(
                        text='Checking step... \\boxed{incorrect}\n',
                        token_ids=[10] * 9,
                        finish_reason='stop',
                    )],
                ),
            ]
            stage2_outputs = [
                SimpleNamespace(
                    prompt_token_ids=[1] * 38,
                    outputs=[SimpleNamespace(
                        text=' Yes',
                        token_ids=[101],
                        logprobs=[{101: lp(math.log(0.8), 1), 102: lp(math.log(0.2), 2)}],
                    )],
                ),
                SimpleNamespace(
                    prompt_token_ids=[1] * 155,
                    outputs=[SimpleNamespace(
                        text=' No',
                        token_ids=[102],
                        logprobs=[{102: lp(math.log(0.9), 1), 101: lp(math.log(0.1), 2)}],
                    )],
                ),
                SimpleNamespace(
                    prompt_token_ids=[1] * 33,
                    outputs=[SimpleNamespace(
                        text=' No',
                        token_ids=[102],
                        # Missing token 101 in top-k logprobs: must safely yield invalid_score, never IndexError.
                        logprobs=[{102: lp(-0.01, 1)}],
                    )],
                ),
            ]
            llm_instance.generate.side_effect = [stage1_outputs, stage2_outputs]

            # Also verify legacy _extract_score_from_logprobs never returns [] when StopIteration skips all tokens.
            self.assertEqual(
                model._extract_score_from_logprobs([{101: lp(-0.01, 1)}], ' Yes', ['s1', 's2']),
                [-1.0, -1.0],
            )

            question = dict(id='q1', question='What is 15% of 200?', options={'A': '30', 'B': '35', 'C': '40'})
            paths = [
                dict(path_id='0', reasoning='200 * 0.15 = 30.', answer='A'),
                dict(path_id='1', reasoning='200 * 0.15 = 35.', answer='B'),
                dict(path_id='2', reasoning='200 * 0.15 = 40.', answer='C'),
                dict(path_id='3', reasoning='   ', answer='B'),
            ]
            cache_file = root / 'cache.jsonl'
            verifier = Verifier({'cache_path': str(cache_file)}, adapter=ThinkPRMAdapter(model))
            result = verifier.verify(question, paths)

            # Verify two-stage LLM calls and intact sampling_params.max_tokens for subsequent questions.
            self.assertEqual(llm_instance.generate.call_count, 2)
            cot_call, dec_call = llm_instance.generate.call_args_list
            self.assertEqual(cot_call.args[1].max_tokens, 127)
            self.assertEqual(cot_call.args[1].stop, ['Is the solution correct?', '</think>'])
            self.assertEqual(dec_call.args[1].max_tokens, 1)
            self.assertEqual(dec_call.args[1].logits_processors, ['mc_processor'])
            self.assertTrue(dec_call.args[0][0].endswith('</think>\nIs the solution correct?'))
            self.assertTrue(dec_call.args[0][1].endswith('\n</think>\nIs the solution correct?'))
            self.assertEqual(model.sampling_params.max_tokens, 128)

            # Path 0: ignores mid-CoT " No", uses Stage 2 P(Yes)=0.8, natural stop.
            p0, p1, p2, p3 = result['path_scores']
            self.assertEqual(p0['status'], 'ok')
            self.assertAlmostEqual(p0['path_score'], 0.8)
            self.assertEqual(p0['prompt_tokens'], 20)
            self.assertEqual(p0['completion_tokens'], 13)
            self.assertEqual(p0['total_tokens'], 33)
            self.assertEqual(p0['finish_reason'], 'stop')
            self.assertFalse(p0['truncated'])
            self.assertTrue(p0['verification_cot'][0].endswith('</think>\nIs the solution correct? Yes'))

            # Path 1: ignores mid-CoT " Yes" on truncated CoT, uses forced Stage 2 P(Yes)=0.1, marked truncated.
            self.assertEqual(p1['status'], 'ok')
            self.assertAlmostEqual(p1['path_score'], 0.1)
            self.assertEqual(p1['prompt_tokens'], 22)
            self.assertEqual(p1['completion_tokens'], 128)
            self.assertEqual(p1['total_tokens'], 150)
            self.assertEqual(p1['finish_reason'], 'length')
            self.assertTrue(p1['truncated'])

            # Path 2: missing opposite logprob cleanly recorded as invalid_score while preserving token metadata.
            self.assertEqual(p2['status'], 'invalid_score')
            self.assertIsNone(p2['path_score'])
            self.assertEqual(p2['total_tokens'], 28)
            self.assertFalse(p2['truncated'])

            # Path 3: empty reasoning skipped model, no fabricated token counts.
            self.assertEqual(p3['status'], 'empty_reasoning')
            self.assertIsNone(p3['total_tokens'])
            self.assertIsNone(p3['truncated'])

            self.assertEqual(result['answer'], 'A')
            self.assertEqual(result['token_usage'], dict(
                prompt_tokens=60,
                completion_tokens=151,
                total_tokens=211,
                n_scored_paths=3,
                n_truncated_paths=1,
            ))

            # Cached reload and offline evaluate preserve exact token_usage & truncation stats.
            cached = Verifier({'cache_path': str(cache_file)}).verify(question, paths)
            self.assertTrue(cached['cache_hit'])
            self.assertEqual(cached['token_usage'], result['token_usage'])

            pred_file = root / 'predictions.jsonl'
            label_file = root / 'labels.jsonl'
            pred_file.write_text(json.dumps({'id': 'q1', 'result': result}) + '\n')
            label_file.write_text(json.dumps({'id': 'q1', 'answer': 'A'}) + '\n')
            report = evaluate(pred_file, label_file)
            self.assertEqual(report['token_usage']['total_tokens'], 211)
            self.assertEqual(report['token_usage']['n_truncated_paths'], 1)
            self.assertAlmostEqual(report['token_usage']['truncation_rate'], 1 / 3)

    def test_bundled_thinkprm_vllm_v1_allowed_token_ids_and_processed_logprobs(self):
        from dataclasses import dataclass
        from verifier.runtime import load_official

        token_map = {' Yes': [101], ' No': [102], 'correct': [201], 'incorrect': [202]}
        tokenizer = Mock()
        tokenizer.eos_token = '<eos>'
        tokenizer.encode.side_effect = lambda text, add_special_tokens=False: token_map.get(text, [999])
        tokenizer.apply_chat_template.side_effect = (
            lambda messages, tokenize=False, add_generation_prompt=True: f"PROMPT:{messages[0]['content']}"
        )

        class FakeSamplingParams:
            __struct_fields__ = ('max_tokens', 'seed', 'temperature', 'n', 'logprobs',
                                 'frequency_penalty', 'stop', 'allowed_token_ids')

            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        @dataclass
        class FakeEngineArgs:
            logprobs_mode: str = 'raw_logprobs'

        llm_instance = Mock()
        llm_cls = Mock(return_value=llm_instance)
        arg_utils_mod = ModuleType('vllm.engine.arg_utils')
        arg_utils_mod.EngineArgs = FakeEngineArgs
        modules = {
            'numpy': ModuleType('numpy'),
            'transformers': SimpleNamespace(AutoTokenizer=Mock(from_pretrained=Mock(return_value=tokenizer))),
            'vllm': SimpleNamespace(LLM=llm_cls, SamplingParams=FakeSamplingParams),
            'vllm.engine': ModuleType('vllm.engine'),
            'vllm.engine.arg_utils': arg_utils_mod,
            'logits_processor_zoo': ModuleType('logits_processor_zoo'),
            'logits_processor_zoo.vllm': SimpleNamespace(MultipleChoiceLogitsProcessor=Mock()),
            'prm': ModuleType('prm'),
            'utils': ModuleType('utils'),
        }

        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}')
            model = load_official({'runtime': {'model_path': directory}})
            self.assertEqual(llm_cls.call_args.kwargs['logprobs_mode'], 'processed_logprobs')

            llm_instance.generate.side_effect = [
                [SimpleNamespace(prompt_token_ids=[1] * 10, outputs=[
                    SimpleNamespace(text='Step 1: ok\n', token_ids=[5] * 4, finish_reason='stop'),
                ])],
                [SimpleNamespace(prompt_token_ids=[1] * 15, outputs=[
                    SimpleNamespace(text=' Yes', token_ids=[101], logprobs=[{101: -0.1, 102: -2.4}]),
                ])],
            ]
            out = model.predict_correctness_batch(['Q'], [['Step 1']])
            dec_params = llm_instance.generate.call_args_list[1].args[1]
            self.assertEqual(dec_params.allowed_token_ids, [101, 102])
            self.assertFalse(hasattr(dec_params, 'logits_processors'))
            self.assertGreater(out[0]['prefix_score'], 0.9)

    def test_memory_budget_does_not_change_raw_score_cache(self):
        import json
        model = OfficialStub()
        question = dict(question='Q', options={'A': '1'})
        paths = [dict(path_id=str(i), reasoning='Step.', answer='A') for i in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            config = {'cache_path': str(Path(directory) / 'cache')}
            first = Verifier(config, adapter=ThinkPRMAdapter(model)).verify(question, paths)
            self.assertFalse(first['cache_hit'])
            for budget in (6, 8):
                config['runtime'] = {'gpu_memory_gb': budget}
                verifier = Verifier(config)
                self.assertTrue(verifier.verify(question, paths)['cache_hit'])
                self.assertEqual(verifier.config['runtime']['gpu_memory_gb'], budget)
            record = json.loads(Path(config['cache_path']).read_text())
            self.assertNotIn('gpu_memory_gb', record['identity']['runtime'])
            config['generation'] = {'seed': 1}
            changed = Verifier(config, adapter=ThinkPRMAdapter(model)).verify(question, paths)
            self.assertFalse(changed['cache_hit'])
        self.assertEqual(model.calls, 2)

    def test_batch_and_evaluation(self):
        import json
        from unittest.mock import patch
        from verifier.__main__ import run, evaluate
        question = dict(id='q1', question='Question', options={'A': '1', 'B': '2'}, gold='B')
        paths = [dict(path_id=str(i), reasoning='A step.', answer=a) for i, a in enumerate(['A', 'A', 'B'])]
        class RecordingStub(OfficialStub):
            def predict_correctness_batch(self, questions, steps):
                assert all('gold' not in q for q in questions)
                return super().predict_correctness_batch(questions, steps)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input').write_text(json.dumps(dict(question=question, paths=paths)) + '\n')
            (root / 'labels').write_text(json.dumps(dict(id='q1', answer='B')) + '\n')
            with patch('verifier.runtime.load_official', return_value=RecordingStub()):
                run({}, root / 'input', root / 'output')
            report = evaluate(root / 'output', root / 'labels')
            self.assertEqual(report['accuracy'], dict(majority_voting=0, weighted_voting=0, best_of_n=1))
            self.assertEqual(report['candidate_coverage'], 1)
            # Also accept flat top-level rows (id/question/options/paths) as exported by self-consistency.
            flat_row = {**question, 'paths': paths}
            (root / 'flat_input').write_text(json.dumps(flat_row) + '\n')
            with patch('verifier.runtime.load_official', return_value=RecordingStub()):
                run({}, root / 'flat_input', root / 'flat_output')
            flat_report = evaluate(root / 'flat_output', root / 'labels')
            self.assertEqual(flat_report['accuracy'], report['accuracy'])

    def test_cached_timing_and_generation_identity(self):
        model = OfficialStub()
        question = dict(question='Q', options={'A': '1'})
        paths = [dict(path_id=str(i), reasoning='Step.', answer='A') for i in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            config = {'cache_path': str(Path(directory) / 'cache'), 'generation': {'seed': 0}}
            first = Verifier(config, adapter=ThinkPRMAdapter(model)).verify(question, paths)
            second = Verifier(config).verify(question, paths)
            self.assertEqual(first['scoring_seconds'], second['scoring_seconds'])
            config['generation']['seed'] = 1
            third = Verifier(config, adapter=ThinkPRMAdapter(model)).verify(question, paths)
            self.assertFalse(third['cache_hit'])
            self.assertEqual(model.calls, 2)


class ConfigDefaultsTests(unittest.TestCase):
    def test_default_paths_and_explicit_overrides(self):
        from verifier.config import resolve_config
        defaults = resolve_config()
        module_dir = Path(__file__).resolve().parents[1] / 'verifier'
        self.assertEqual(defaults['runtime']['model_path'], str(module_dir / 'models' / 'ThinkPRM-1.5B'))
        self.assertEqual(defaults['cache_path'], str(module_dir / 'cache' / 'scores.jsonl'))
        self.assertEqual(defaults['generation']['n_verify'], 1)
        self.assertEqual(defaults['generation']['temperature'], 0.0)
        self.assertIsNone(defaults['runtime']['gpu_memory_gb'])
        custom = resolve_config({'runtime': {'model_path': '/custom/model'}, 'cache_path': None})
        self.assertEqual(custom['runtime']['model_path'], '/custom/model')
        self.assertIsNone(custom['cache_path'])
        self.assertIsNone(Verifier({'cache_path': None}).cache_path)

    def test_paths_from_another_working_directory(self):
        import os
        from verifier.config import resolve_config
        before = resolve_config()
        previous_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                current_directory = Path.cwd()
                defaults = resolve_config()
                self.assertEqual(defaults['runtime']['model_path'], before['runtime']['model_path'])
                self.assertEqual(defaults['cache_path'], before['cache_path'])
                explicit = resolve_config({'runtime': {'model_path': 'my/model'},
                                           'cache_path': 'my/cache.jsonl'})
                self.assertEqual(explicit['runtime']['model_path'], str(current_directory / 'my' / 'model'))
                self.assertEqual(explicit['cache_path'], str(current_directory / 'my' / 'cache.jsonl'))
                absolute = resolve_config({'runtime': {'model_path': before['runtime']['model_path']},
                                           'cache_path': before['cache_path']})
                self.assertEqual(absolute['runtime']['model_path'], before['runtime']['model_path'])
                self.assertEqual(absolute['cache_path'], before['cache_path'])
                verifier = Verifier({'cache_path': None})
                self.assertEqual(verifier.config['runtime']['model_path'], before['runtime']['model_path'])
            finally:
                os.chdir(previous_directory)

    def test_omitted_defaults_share_persistent_cache(self):
        from unittest.mock import patch
        from verifier.config import resolve_config
        model = OfficialStub()
        question = dict(question='Q', options={'A': '1'})
        paths = [dict(path_id=str(i), reasoning='Step.', answer='A') for i in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            cache_path = str(Path(directory) / 'nested' / 'scores.jsonl')
            with patch('verifier.config.DEFAULT_CACHE_PATH', cache_path):
                first = Verifier(adapter=ThinkPRMAdapter(model)).verify(question, paths)
                explicit = resolve_config()
                explicit['scoring'] = {'splitter': 'structured'}
                second = Verifier(explicit).verify(question, paths)
            self.assertTrue(Path(cache_path).is_file())
        self.assertFalse(first['cache_hit'])
        self.assertTrue(second['cache_hit'])
        self.assertEqual(model.calls, 1)

    def test_runtime_uses_default_local_path(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from verifier.runtime import load_official
        factory = Mock(return_value=SimpleNamespace(sampling_params=SimpleNamespace(max_tokens=8192)))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}')
            with patch('verifier.config.DEFAULT_MODEL_PATH', directory), patch.dict(sys.modules, {'torch': fake_torch()}):
                load_official({}, factory)
        self.assertEqual(factory.call_args.kwargs['model_name_or_path'], str(Path(directory).resolve()))

    def test_step_defaults_depend_on_selection_and_allow_override(self):
        from verifier import VerificationResult
        class StepAdapter:
            score_level = 'step'
            def score_batch(self, question, paths):
                return [VerificationResult(path_id=p['path_id'], step_scores=[0.8, 0.5]) for p in paths]
        paths = [dict(path_id='0', reasoning='Step.', answer='A')]
        for method, override, expected_method, expected_score in (
            ('weighted_voting', None, 'product', 0.4),
            ('best_of_n', None, 'min', 0.5),
            ('best_of_n', 'mean', 'mean', 0.65),
        ):
            with self.subTest(method=method, override=override):
                config = {'cache_path': None, 'selection': {'method': method}}
                if override:
                    config['scoring'] = {'aggregation': override}
                result = Verifier(config, adapter=StepAdapter()).verify({'question': 'Q'}, paths)
                self.assertEqual(result['aggregation_method'], expected_method)
                self.assertAlmostEqual(result['path_scores'][0]['path_score'], expected_score)

    def test_unsplit_adapter_ignores_splitter_and_preserves_reasoning(self):
        from verifier import VerificationResult
        class UnsplitAdapter:
            requires_steps = False
            score_level = 'path'
            def score_batch(self, question, paths):
                self.received = paths
                return [VerificationResult(path_id=p['path_id'], path_score=0.7) for p in paths]
        adapter = UnsplitAdapter()
        paths = [dict(path_id='0', reasoning='First.\n\nSecond.', answer='A')]
        config = {'cache_path': None, 'scoring': {'splitter': 'ignored-value'}}
        verifier = Verifier(config, adapter=adapter)
        first = verifier.verify({'question': 'Q'}, paths)
        self.assertEqual(first['answer'], 'A')
        self.assertIsNone(adapter.received[0]['steps'])
        self.assertEqual(adapter.received[0]['reasoning'], paths[0]['reasoning'])
        self.assertEqual(verifier.config['scoring'], {})
        empty = verifier.verify({'question': 'Q'}, [dict(path_id='1', reasoning=' ', answer='B')])
        self.assertEqual(empty['path_scores'][0]['status'], 'empty_reasoning')


if __name__ == '__main__':
    unittest.main()
