import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from verifier import SplitDiagnostics, ThinkPRMAdapter, Verifier, split_steps, split_steps_with_meta
from verifier.core import split_steps as core_split_steps


class StepSplitterTests(unittest.TestCase):
    def test_reexport_and_default_strategy_compatibility(self):
        self.assertIs(split_steps, core_split_steps)
        meta = split_steps_with_meta('Step 1: Convert 15% to 0.15.\nStep 2: 200 * 0.15 = 30.')
        self.assertIsInstance(meta, SplitDiagnostics)
        self.assertEqual(meta.strategy, 'structured')
        self.assertEqual(meta.detected_structure, 'explicit_steps')
        self.assertEqual(meta.steps, ['Convert 15% to 0.15.', '200 * 0.15 = 30.'])

    def test_explicit_coj_headers_markdown_and_trailing_conclusion(self):
        text = (
            "Let's follow the specified reasoning plan:\n\n"
            "## Step 1: Identify individual pipe rates\n\n"
            "Pipe A fills 1/6 per hour and Pipe B fills 1/3 per hour.\n\n"
            "## Step 2: Combine rates and invert\n\n"
            "1/6 + 1/3 = 1/2 tank per hour, so time = 2 hours.\n\n"
            "Therefore, the final answer is $\\boxed{B}$. I hope it is correct."
        )
        steps = split_steps(text)
        self.assertEqual(len(steps), 3)
        # No duplicate 'Step 1:' or错位 header-only step; header stays attached to its body.
        self.assertTrue(all(not s.lower().startswith('step ') for s in steps))
        self.assertIn('Pipe A fills 1/6 per hour', steps[0])
        self.assertIn('1/6 + 1/3 = 1/2', steps[1])
        # Closing politeness stays merged into the conclusion step rather than becoming Step 4.
        self.assertTrue(steps[2].startswith('Therefore, the final answer is'))
        self.assertTrue(steps[2].endswith('I hope it is correct.'))

    def test_bold_and_bracketed_step_headers_without_dangling_markers(self):
        bold_text = (
            "**Step 1: Set up equation**\n"
            "0.8x = 96\n"
            "**Step 2:** Solve for x: x = 120."
        )
        steps = split_steps(bold_text)
        self.assertEqual(steps, ['Set up equation:\n0.8x = 96', 'Solve for x: x = 120.'])
        self.assertTrue(all('**' not in s for s in steps))

        bracket_text = '[Step 1] 48 + 32 = 80.\n[Step 2] 80 - 65 = 15.'
        self.assertEqual(split_steps(bracket_text), ['48 + 32 = 80.', '80 - 65 = 15.'])

    def test_heterogeneous_formats_produce_commensurate_steps(self):
        # Same logic formatted three ways across Self-Consistency prompts (list, single-paragraph, double-newline).
        numbered = (
            '1. Pipe A takes 6 hours and Pipe B takes 3 hours.\n'
            '2. Combined rate is 1/6 + 1/3 = 1/2.\n'
            '3. Therefore it takes 2 hours, option B.'
        )
        prose = (
            'Pipe A takes 6 hours and Pipe B takes 3 hours. '
            'Combined rate is 1/6 + 1/3 = 1/2. '
            'Therefore it takes 2 hours, option B.'
        )
        paragraphs = (
            'Pipe A takes 6 hours and Pipe B takes 3 hours.\n\n'
            'Combined rate is 1/6 + 1/3 = 1/2.\n\n'
            'Therefore it takes 2 hours, option B.'
        )
        bulleted = (
            '- Rewrite the quadratic as $(x - 7)(x + 2) = 0$.\n'
            '- Solving gives $x = 7$ or $x = -2$.\n'
            '- Taking the positive root gives $x = 7$.'
        )
        for sample in (numbered, prose, paragraphs, bulleted):
            with self.subTest(sample=sample[:25]):
                steps = split_steps(sample)
                self.assertEqual(len(steps), 3)

    def test_abbreviations_currency_numbers_and_equations_across_strategies(self):
        # Fixes hybrid's missing abbreviation protection, currency '$' false-span bug, and digit-initial sentences.
        gsm_text = (
            'Dr. Lee buys items with decimal prices, e.g. notebooks at $4.50 and pens at $1.25. '
            '3 * 4.50 = $13.50 for notebooks. '
            '2 * 1.25 = $2.50 for pens. '
            '$13.50 + $2.50 = $16.00, cf. Eq. 1 in U.S. dollars.'
        )
        for strategy in ('structured', 'sentence', 'hybrid'):
            with self.subTest(strategy=strategy):
                steps = split_steps(gsm_text, strategy=strategy)
                self.assertEqual(len(steps), 4)
                self.assertTrue(steps[0].startswith('Dr. Lee buys items'))
                self.assertTrue(steps[1].startswith('3 * 4.50'))
                self.assertTrue(steps[2].startswith('2 * 1.25'))
                self.assertIn('Eq. 1 in U.S. dollars.', steps[3])

        # Lowercase variable equation start vs multi-letter English word after abbreviation.
        alg_text = 'Let x be the marked price. x * 0.8 = 96. approx. equal to 120, so x = 120.'
        steps = split_steps(alg_text, strategy='structured')
        self.assertEqual(steps[0], 'Let x be the marked price.')
        self.assertEqual(steps[1], 'x * 0.8 = 96. approx. equal to 120, so x = 120.')

        # Inline enumeration vs sentence-ending number/option letter.
        inline_enum = '1. Pipe A fills 1/6. 2. Pipe B fills 1/3.'
        self.assertEqual(split_steps(inline_enum, strategy='sentence'),
                         ['Pipe A fills 1/6.', 'Pipe B fills 1/3.'])
        option_end = 'Total time is 2. We rule out A. Therefore select B.'
        self.assertEqual(split_steps(option_end, strategy='sentence'),
                         ['Total time is 2.', 'We rule out A.', 'Therefore select B.'])

        # Factorials and ellipses do not trigger false sentence splits.
        combinatorics = 'Note that 5! = 120 and 1 + 2 + ... + N = N(N+1)/2. Next divide by 2.'
        self.assertEqual(split_steps(combinatorics, strategy='sentence'),
                         ['Note that 5! = 120 and 1 + 2 + ... + N = N(N+1)/2.', 'Next divide by 2.'])

    def test_multiline_latex_protection_and_colon_lead_in_coalescing(self):
        latex_text = (
            'We factor and solve the system:\n\n'
            '$$\\begin{aligned}\n'
            'x + y &= 10 \\\\\n\n'
            'x - y &= 4\n'
            '\\end{aligned}$$\n\n'
            'Adding both equations gives $2x = 14$, so $x = \\boxed{7}$.'
        )
        structured_steps = split_steps(latex_text, strategy='structured')
        self.assertEqual(len(structured_steps), 2)
        self.assertIn('We factor and solve the system:', structured_steps[0])
        self.assertIn('\\begin{aligned}', structured_steps[0])
        self.assertIn('\\end{aligned}$$', structured_steps[0])
        self.assertTrue(structured_steps[1].startswith('Adding both equations'))

        # Even under hybrid, multi-line display math stays atomic rather than splintering by line.
        hybrid_steps = split_steps(latex_text, strategy='hybrid')
        self.assertTrue(any('\\begin{aligned}' in s and '\\end{aligned}$$' in s for s in hybrid_steps))

    def test_qwen3_think_tag_scenarios_and_glitched_tags(self):
        # 1. Empty <think></think> emitted by Qwen3 non-thinking chat template.
        empty_think = '<think>\n\n</think>\n\nStep 1: 15% of 200 = 30.\nStep 2: Answer is A.'
        meta = split_steps_with_meta(empty_think)
        self.assertTrue(meta.had_think_tags)
        self.assertEqual(meta.think_action, 'discarded_empty_think')
        self.assertEqual(meta.steps, ['15% of 200 = 30.', 'Answer is A.'])

        # 2. Small-model glitched/spaced <thi nk> or < think > leaked before a full guided CoJ solution.
        leaked_glitch = (
            '<thi nk>Wait, let me scribble: maybe 35? No, 200 * 0.15 = 30.</thi nk>\n'
            'Step 1: Convert 15% to 0.15.\n'
            'Step 2: Multiply 200 * 0.15 = 30, so choose A.'
        )
        meta_glitch = split_steps_with_meta(leaked_glitch)
        self.assertEqual(meta_glitch.think_action, 'used_outside')
        self.assertEqual(meta_glitch.steps, ['Convert 15% to 0.15.', 'Multiply 200 * 0.15 = 30, so choose A.'])
        self.assertTrue(all('scribble' not in s and 'thi' not in s.lower() for s in meta_glitch.steps))

        # 3. Direct < think > output (either no post-think text or unclosed <think> on truncation).
        direct_think = '< think >\nFirst, 48 + 32 = 80 muffins.\nSecond, 80 - 65 = 15 muffins left.\n</ think >'
        meta_direct = split_steps_with_meta(direct_think)
        self.assertEqual(meta_direct.think_action, 'used_think_only')
        self.assertEqual(meta_direct.steps, ['First, 48 + 32 = 80 muffins.', 'Second, 80 - 65 = 15 muffins left.'])

        unclosed_think = '<think>\nStep 1: Rate is 1/6 + 1/3 = 1/2.\nStep 2: Time is 2 hours.'
        self.assertEqual(split_steps(unclosed_think), ['Rate is 1/6 + 1/3 = 1/2.', 'Time is 2 hours.'])

        # 4. Thinking mode where <think> holds the derivation and post-</think> only has a bare final answer stub.
        think_plus_stub = (
            '<think>\n'
            'Pipe A fills 1/6 per hour and Pipe B fills 1/3 per hour.\n\n'
            'Together they fill 1/6 + 1/3 = 1/2 of the tank per hour, taking 2 hours.\n'
            '</think>\n\n'
            'Therefore, the answer is B.'
        )
        meta_stub = split_steps_with_meta(think_plus_stub)
        self.assertEqual(meta_stub.think_action, 'used_think_plus_answer_stub')
        self.assertEqual(len(meta_stub.steps), 3)
        self.assertEqual(meta_stub.steps[-1], 'Therefore, the answer is B.')

        # 5. Orphan closing </think> when '<think>' was part of the generation prompt prefix.
        orphan_close = (
            'Scratchpad thought before closing tag.\n</think>\n'
            'Step 1: 120 / 60 = 2 hours.\nStep 2: 120 / 40 = 3 hours.\nStep 3: 240 / 5 = 48 mph.'
        )
        self.assertEqual(split_steps(orphan_close),
                         ['120 / 60 = 2 hours.', '120 / 40 = 3 hours.', '240 / 5 = 48 mph.'])

        # 6. Explicit think_mode='prefer_think' forces using <think> trace even when post-think has multi-step text.
        self.assertEqual(
            split_steps(leaked_glitch, think_mode='prefer_think'),
            ['Wait, let me scribble: maybe 35?', 'No, 200 * 0.15 = 30.'],
        )

    def test_max_steps_guardrail_coalesces_long_monologue(self):
        long_trace = '\n\n'.join(f'Observation {i}: value_{i} = {i} + 1 = {i + 1}.' for i in range(1, 31))
        steps = split_steps(long_trace, strategy='structured', max_steps=12)
        self.assertEqual(len(steps), 12)
        self.assertIn('Observation 1:', steps[0])
        self.assertIn('Observation 30:', steps[-1])

    def test_verifier_handles_empty_after_think_stripping_and_think_mode_cache_isolation(self):
        model = Mock()
        model.predict_correctness_batch.return_value = [dict(prefix_score=0.9, outputs=['ok'], step_labels=[[1]])]
        paths = [
            dict(path_id='0', reasoning='<think>\n   \n</think>', answer='A'),
            dict(path_id='1', reasoning='<thi nk>   </thi nk>\n---\n', answer='B'),
            dict(path_id='2', reasoning='<think>200 * 0.15 = 30.</think>\nStep 1: 200 * 0.15 = 30.\nStep 2: Choose A.', answer='A'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            cache_path = str(Path(directory) / 'cache.jsonl')
            v_auto = Verifier({'cache_path': cache_path}, adapter=ThinkPRMAdapter(model))
            res_auto = v_auto.verify({'question': 'What is 15% of 200?'}, paths)
            self.assertEqual(model.predict_correctness_batch.call_count, 1)
            # Only path 2 was sent to ThinkPRM; paths 0 and 1 became empty after stripping <think> / '---'.
            sent_steps = model.predict_correctness_batch.call_args.args[1]
            self.assertEqual(sent_steps, [['200 * 0.15 = 30.', 'Choose A.']])
            self.assertEqual([r['status'] for r in res_auto['path_scores']],
                             ['empty_reasoning', 'empty_reasoning', 'ok'])
            self.assertEqual(res_auto['answer'], 'A')

            # Switching scoring.think_mode isolates cache and sends the <think> content instead.
            v_think = Verifier(
                {'cache_path': cache_path, 'scoring': {'think_mode': 'prefer_think'}},
                adapter=ThinkPRMAdapter(model),
            )
            res_think = v_think.verify({'question': 'What is 15% of 200?'}, paths)
            self.assertFalse(res_think['cache_hit'])
            self.assertEqual(model.predict_correctness_batch.call_count, 2)
            self.assertEqual(model.predict_correctness_batch.call_args.args[1], [['200 * 0.15 = 30.']])

    def test_bundled_candidates_jsonl_splits_cleanly(self):
        candidates_file = Path(__file__).resolve().parents[1] / 'verifier' / 'examples' / 'candidates.jsonl'
        records = [json.loads(line) for line in candidates_file.read_text(encoding='utf-8').splitlines() if line.strip()]
        for item in records:
            for path in item['paths']:
                steps = split_steps(path['reasoning'])
                if path['reasoning'].strip():
                    self.assertGreaterEqual(len(steps), 1)
                    for step in steps:
                        self.assertFalse(step.lower().startswith('step '))
                        self.assertNotIn('<think>', step.lower())
                        self.assertNotIn('</think>', step.lower())
                else:
                    self.assertEqual(steps, [])


if __name__ == '__main__':
    unittest.main()
