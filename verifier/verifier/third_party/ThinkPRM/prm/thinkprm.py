"""
ThinkPRM: Process Reward Models That Think

This module provides the ThinkPRM implementation, a generative PRM that can
think longer and scale compute through multi-round reasoning and verification.
"""

from typing import List, Tuple, Dict, Optional
import math
import os
import re
import logging
import numpy as np
import torch
from transformers import AutoTokenizer
from ..utils.answer_utils import extract_step_labels
from ..utils.helper import format_verification_cot_for_thinkprm
from logits_processor_zoo.vllm import MultipleChoiceLogitsProcessor

# Conditional imports for optional dependencies
from vllm import LLM, SamplingParams

logger = logging.getLogger(__name__)


def _supports_allowed_token_ids() -> bool:
    return 'allowed_token_ids' in getattr(SamplingParams, '__struct_fields__', ())


def _supports_processed_logprobs() -> bool:
    try:
        from vllm.engine.arg_utils import EngineArgs
    except Exception:
        return False
    return 'logprobs_mode' in getattr(EngineArgs, '__dataclass_fields__', {})


class ThinkPRM:
    """
    ThinkPRM: A generative Process Reward Model that can think longer and scale compute.
    
    This PRM implementation supports multi-round reasoning and verification, allowing
    the model to engage in extended thinking processes before making final decisions.
    
    Attributes:
        llm: The underlying language model for generation
        tokenizer: Tokenizer for the model
        correct_token: Token used to indicate correct reasoning
        incorrect_token: Token used to indicate incorrect reasoning
        n_thinking_rounds: Number of thinking rounds for multi-round verification
        trigger_phrases: Phrases used to trigger additional thinking rounds
    """
    
    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 4096,
        seed: int = 0,
        n: int = 1,
        temperature: float = 0.7,
        decision_temperature: float = 1.0,
        enable_prefix_caching: bool = True,
        max_gen_tokens: Optional[int] = None,
        n_thinking_rounds: int = 1,
        multiround_verifier: bool = False,
        tensor_parallel_size: Optional[int] = None,
        gpu_memory_utilization: float = 0.8,
    ) -> None:
        """
        Initialize ThinkPRM.
        
        Args:
            model_name_or_path: Path or name of the model to load
            max_length: Maximum sequence length for the model
            seed: Random seed for reproducibility
            n: Number of samples to generate
            temperature: Sampling temperature for generation
            decision_temperature: Temperature for decision confidence calculation
            enable_prefix_caching: Whether to enable prefix caching
            max_gen_tokens: Maximum tokens to generate (defaults to max_length)
            n_thinking_rounds: Number of thinking rounds for multi-round verification
            multiround_verifier: Whether to use multi-round verification
            tensor_parallel_size: Number of GPUs for tensor parallelism
            gpu_memory_utilization: Fraction of each GPU's memory available to vLLM
        """
            
        logger.info(f"Loading ThinkPRM model from {model_name_or_path}")
        
        # Set up tensor parallelism
        if tensor_parallel_size is None:
            tensor_parallel_size = torch.cuda.device_count()
            
        logger.info(f"Max CoT verification length: {max_length}")
        
        # Initialize the language model
        llm_kwargs = dict(
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_length,
            max_logprobs=100,
            enable_prefix_caching=enable_prefix_caching,
        )
        # vLLM V1 drops per-request SamplingParams.logits_processors; native
        # allowed_token_ids + processed_logprobs enforces the same 2-token mask.
        self._use_allowed_token_ids = _supports_allowed_token_ids()
        if self._use_allowed_token_ids and _supports_processed_logprobs():
            llm_kwargs['logprobs_mode'] = 'processed_logprobs'
        self.llm = LLM(
            model_name_or_path,
            **llm_kwargs,
        )
        
        # Initialize tokenizer and configuration
        # Load local tokenizer files only, without changing the Harness's global HF offline settings.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=True)
        self.seed = seed
        self.max_length = max_length
        self.decision_temperature = decision_temperature
        
        # Set up thinking configuration
        self.max_gen_tokens = max_gen_tokens if max_gen_tokens is not None else max_length
        self.n_thinking_rounds = n_thinking_rounds
        self.trigger_phrases = [
            "Let me double check", 
            "Let's verify again", 
            "Did I miss something?"
        ]

        # Set up sampling parameters
        self.sampling_params = SamplingParams(
            max_tokens=self.max_gen_tokens,
            seed=seed,
            temperature=temperature,
            n=n,
            logprobs=100,
            frequency_penalty=0,
        )

        # Set up decision tokens
        self.correct_token = " Yes" #### for the whole prefix
        self.incorrect_token = " No"
        self.step_correct_token = "correct" #### for the step-by-step verification
        self.step_incorrect_token = "incorrect"
        
        
        self.correct_token_id = self.tokenizer.encode(self.correct_token, add_special_tokens=False)[-1]
        self.incorrect_token_id = self.tokenizer.encode(self.incorrect_token, add_special_tokens=False)[-1]
        self.step_correct_token_id = self.tokenizer.encode(self.step_correct_token, add_special_tokens=False)[-1]
        self.step_incorrect_token_id = self.tokenizer.encode(self.step_incorrect_token, add_special_tokens=False)[-1]
        
        # Set up multi-round verification if enabled
        if multiround_verifier:
            self.predict_correctness_batch = self.predict_correctness_batch_sequential_scaling

    def format_cot_data(self, problem: str, solution: str) -> str:
        """
        Format chain-of-thought data for ThinkPRM.
        
        Args:
            problem: The problem statement
            solution: The solution steps
            
        Returns:
            Formatted input text for the model
        """
        return format_verification_cot_for_thinkprm(self.tokenizer, problem, solution)
        
    def process_example(self, question: str, prefix_steps: List[str]) -> str:
        """
        Process a single example by formatting the question and steps.
        
        Args:
            question: The question to be answered
            prefix_steps: List of reasoning steps
            
        Returns:
            Formatted input text for the model
        """
        # Format steps with tags
        formatted_steps = ''
        for sdx, step in enumerate(prefix_steps):
            formatted_steps += f'Step {sdx+1}: {step}\n'
                    
        formatted_steps = formatted_steps.strip()
        # Format prompt with tagged response
        input_text = self.format_cot_data(question, formatted_steps)
        return input_text

    def _extract_score_from_logprobs(
        self, 
        verification_logprobs: List[Dict], 
        verification_output: str, 
        prefix_steps: List[str]
    ) -> List[float]:
        """
        Extract step scores from logprobs by comparing Yes/No token probabilities.
        
        Args:
            verification_logprobs: Log probabilities from the model
            verification_output: Generated verification text
            prefix_steps: List of reasoning steps
            
        Returns:
            List of confidence scores for each step
        """
        # Map of positive tokens to their negative counterparts
        token_pairs = {
            self.correct_token: self.incorrect_token,
        }
        
        # Create mapping of token IDs for positive/negative pairs
        pos_to_neg_token_ids = {
            self.tokenizer.encode(pos_token, add_special_tokens=False)[-1]: 
            self.tokenizer.encode(neg_token, add_special_tokens=False)[-1]
            for pos_token, neg_token in token_pairs.items()
        }
        
        neg_to_pos_token_ids = {v: k for k, v in pos_to_neg_token_ids.items()}
        
        # Get set of all token IDs we care about
        valid_token_ids = set(pos_to_neg_token_ids.keys()) | set(pos_to_neg_token_ids.values())
    
        scores = []
        label_positions = []
        label_tokens = []
        
        default_scores = [-1.0] * max(1, len(prefix_steps))
        if not verification_logprobs or self.decision_temperature <= 0:
            return default_scores

        # First pass: find positions of all Yes/No decisions
        for position, logprob_info in enumerate(verification_logprobs):
            if not logprob_info:
                continue
            top_token = next((token_id for token_id, info in logprob_info.items()
                              if getattr(info, 'rank', None) == 1), None)
            if top_token in valid_token_ids:
                label_positions.append(position)
                label_tokens.append(top_token)
        
        if not label_positions:
            return default_scores  # Return default scores if no decisions found
            
        # Second pass: compute confidence scores for each decision
        for position, token in zip(label_positions, label_tokens):
            logprob_info = verification_logprobs[position]
            
            if token in pos_to_neg_token_ids:
                pos_token = token
                neg_token = pos_to_neg_token_ids[token]
            elif token in neg_to_pos_token_ids:
                pos_token = neg_to_pos_token_ids[token]
                neg_token = token
            else:
                raise ValueError(f"Token {token} is not in the token mapping")
            
            try:
                pos_logprob = next(lp.logprob for token_id, lp in logprob_info.items() 
                                if token_id == pos_token)
                neg_logprob = next(lp.logprob for token_id, lp in logprob_info.items() 
                                if token_id == neg_token)
                if not (math.isfinite(pos_logprob) and math.isfinite(neg_logprob)):
                    continue
                
                # Calculate confidence score using log-stabilized softmax with temperature
                scaled_pos = pos_logprob / self.decision_temperature
                scaled_neg = neg_logprob / self.decision_temperature
                max_scaled = max(scaled_pos, scaled_neg)
                pos_score = math.exp(scaled_pos - max_scaled)
                neg_score = math.exp(scaled_neg - max_scaled)
                confidence = pos_score / (pos_score + neg_score)
                
                scores.append(confidence)
                
            except StopIteration:
                continue
        
        return scores if scores else default_scores

    def _extract_decision_score(self, decision_logprobs: Optional[List[Dict]]) -> float:
        """Extract P(Yes) from the constrained 1-token final decision logprobs."""
        if (not decision_logprobs or not decision_logprobs[0]
                or self.correct_token_id == self.incorrect_token_id
                or self.decision_temperature <= 0):
            return -1.0
        logprob_info = decision_logprobs[0]
        if self.correct_token_id not in logprob_info or self.incorrect_token_id not in logprob_info:
            return -1.0
        pos_entry = logprob_info[self.correct_token_id]
        neg_entry = logprob_info[self.incorrect_token_id]
        pos_logprob = pos_entry.logprob if hasattr(pos_entry, 'logprob') else float(pos_entry)
        neg_logprob = neg_entry.logprob if hasattr(neg_entry, 'logprob') else float(neg_entry)
        if not (math.isfinite(pos_logprob) and math.isfinite(neg_logprob)):
            return -1.0
        scaled_pos = pos_logprob / self.decision_temperature
        scaled_neg = neg_logprob / self.decision_temperature
        max_scaled = max(scaled_pos, scaled_neg)
        pos_score = math.exp(scaled_pos - max_scaled)
        neg_score = math.exp(scaled_neg - max_scaled)
        return float(pos_score / (pos_score + neg_score))

    @staticmethod
    def _build_predecision_suffix(input_text: str, clean_cot: str, predecision_string: str) -> str:
        """Close </think> when needed and append 'Is the solution correct?' matching training format."""
        needs_close_think = ('<think>' in input_text or '<think>' in clean_cot) and '</think>' not in clean_cot
        suffix = ''
        if needs_close_think:
            if clean_cot and not clean_cot.endswith('\n'):
                suffix += '\n'
            suffix += '</think>\n'
        elif clean_cot and not clean_cot.endswith('\n'):
            suffix += '\n'
        if not clean_cot.rstrip().endswith(predecision_string):
            suffix += predecision_string
        return suffix

    def _process_batch_outputs(
        self, 
        outputs: List, 
        inputs: List[str], 
        prefix_steps_batch: List[List[str]]
    ) -> List[Tuple[float, Dict]]:
        """
        Process outputs from a batch generation.
        
        Args:
            outputs: Model outputs from generation
            inputs: Input texts used for generation
            prefix_steps_batch: Batch of prefix steps
            
        Returns:
            List of tuples containing scores and info dictionaries
        """
        results = []
        for i, input_text in enumerate(inputs):
            # Process all generations for this input
            all_prefix_scores = []
            all_step_labels = []
            all_outputs = []
            
            for output in outputs[i].outputs:
                verification_output = output.text
                verification_logprobs = output.logprobs
                
                if os.environ.get('DEBUG'):
                    import ipdb; ipdb.set_trace()
                
                prefix_scores = self._extract_score_from_logprobs(
                    verification_logprobs, verification_output, prefix_steps_batch[i]
                )
                        
                step_labels = extract_step_labels(
                    verification_output, 
                    correct_token=self.step_correct_token, 
                    incorrect_token=self.step_incorrect_token
                )
                if not step_labels:
                    logger.warning("No correct/incorrect decisions generated")
                    
                if len(step_labels) < len(prefix_steps_batch[i]):
                    #### model stopped after an incorrect step, pad with 0
                    step_labels = step_labels + [0] * (len(prefix_steps_batch[i]) - len(step_labels))

                all_prefix_scores.append(prefix_scores[-1]) #### the last step score is the full prefix score
                all_step_labels.append(step_labels)
                all_outputs.append(verification_output)
                
            if not all_prefix_scores:
                all_prefix_scores = [-1]
                
            if not all_step_labels:
                all_step_labels = [None]
             
            full_prefix_score = np.mean(all_prefix_scores) ## average across parallel cots

            info = {
                'step_labels': all_step_labels, 
                'inputs': input_text,
                'outputs': all_outputs,
                'prefix_score': full_prefix_score,  
            }
            
            results.append(info)
        
        return results

    def predict_correctness_batch(
        self, 
        questions: List[str], 
        prefix_steps_batch: List[List[str]]
    ) -> List[Dict]:
        """
        Predict correctness for a batch of questions and reasoning steps using two-stage
        generation: (1) generate verification CoT until '</think>' or 'Is the solution correct?',
        then (2) append 'Is the solution correct?' and force a constrained ' Yes'/' No' decision.
        This prevents mid-CoT ' Yes'/' No' tokens on truncated chains from producing false scores
        and avoids IndexError when unmasked logprobs omit the opposite token.
        """
        if not questions:
            return []

        inputs = [
            self.process_example(question, prefix_steps) 
            for question, prefix_steps in zip(questions, prefix_steps_batch)
        ]

        configured_max_tokens = getattr(self.sampling_params, 'max_tokens', None) or self.max_gen_tokens
        cot_max_tokens = max(1, configured_max_tokens - 1)
        predecision_string = 'Is the solution correct?'
        cot_sampling_params = SamplingParams(
            max_tokens=cot_max_tokens,
            seed=getattr(self.sampling_params, 'seed', self.seed),
            temperature=getattr(self.sampling_params, 'temperature', 0.0),
            n=getattr(self.sampling_params, 'n', 1),
            frequency_penalty=getattr(self.sampling_params, 'frequency_penalty', 0),
            stop=[predecision_string, '</think>'],
        )
        cot_outputs = self.llm.generate(inputs, cot_sampling_params, use_tqdm=False)

        eos_token = getattr(self.tokenizer, 'eos_token', None)
        predecision_prompts = []
        staged_branches = []
        for input_text, cot_output in zip(inputs, cot_outputs):
            branches = []
            for sample in getattr(cot_output, 'outputs', ()) or ():
                raw_cot = getattr(sample, 'text', '') or ''
                clean_cot = raw_cot.replace(eos_token, '') if isinstance(eos_token, str) and eos_token else raw_cot
                suffix = self._build_predecision_suffix(input_text, clean_cot, predecision_string)
                predecision_prompts.append(input_text + clean_cot + suffix)
                branches.append((sample, clean_cot, suffix))
            staged_branches.append(branches)

        final_decisions = []
        if predecision_prompts:
            decision_kwargs = dict(
                max_tokens=1,
                seed=getattr(self.sampling_params, 'seed', self.seed),
                temperature=0.0,
                n=1,
                logprobs=100,
            )
            if getattr(self, '_use_allowed_token_ids', False):
                decision_kwargs['allowed_token_ids'] = [self.correct_token_id, self.incorrect_token_id]
            else:
                multiple_choice_processor = MultipleChoiceLogitsProcessor(
                    tokenizer=self.tokenizer,
                    choices=[self.correct_token, self.incorrect_token],
                )
                decision_kwargs['logits_processors'] = [multiple_choice_processor]
            decision_sampling_params = SamplingParams(**decision_kwargs)
            final_decisions = self.llm.generate(
                predecision_prompts,
                decision_sampling_params,
                use_tqdm=False,
            )

        results = []
        decision_idx = 0
        for i, (input_text, cot_output, branches) in enumerate(zip(inputs, cot_outputs, staged_branches)):
            prompt_token_ids = getattr(cot_output, 'prompt_token_ids', None)
            prompt_tokens = len(prompt_token_ids) if prompt_token_ids is not None else None
            all_prefix_scores = []
            all_step_labels = []
            all_outputs = []
            all_completion_tokens = []
            all_finish_reasons = []

            for sample, clean_cot, suffix in branches:
                decision_batch = final_decisions[decision_idx] if decision_idx < len(final_decisions) else None
                decision_idx += 1
                decision_outputs = getattr(decision_batch, 'outputs', None) if decision_batch is not None else None
                decision_sample = decision_outputs[0] if decision_outputs else None
                decision_text = getattr(decision_sample, 'text', '') if decision_sample is not None else ''
                decision_logprobs = getattr(decision_sample, 'logprobs', None) if decision_sample is not None else None

                score = self._extract_decision_score(decision_logprobs)
                step_labels = extract_step_labels(
                    clean_cot,
                    correct_token=self.step_correct_token,
                    incorrect_token=self.step_incorrect_token,
                )
                if not step_labels:
                    logger.warning("No correct/incorrect decisions generated")
                if len(step_labels) < len(prefix_steps_batch[i]):
                    step_labels = step_labels + [0] * (len(prefix_steps_batch[i]) - len(step_labels))

                cot_token_ids = getattr(sample, 'token_ids', None)
                dec_token_ids = getattr(decision_sample, 'token_ids', None) if decision_sample is not None else None
                if cot_token_ids is not None and dec_token_ids is not None:
                    all_completion_tokens.append(len(cot_token_ids) + len(dec_token_ids))
                else:
                    all_completion_tokens.append(None)

                all_finish_reasons.append(getattr(sample, 'finish_reason', None))
                all_prefix_scores.append(score)
                all_step_labels.append(step_labels)
                all_outputs.append(clean_cot + suffix + decision_text)

            if not all_prefix_scores or any(s < 0 for s in all_prefix_scores):
                full_prefix_score = -1.0
            else:
                full_prefix_score = sum(all_prefix_scores) / len(all_prefix_scores)

            if not all_step_labels:
                all_step_labels = [None]

            if all_completion_tokens and all(t is not None for t in all_completion_tokens):
                completion_tokens = sum(all_completion_tokens)
            else:
                completion_tokens = None
            total_tokens = (prompt_tokens + completion_tokens
                            if prompt_tokens is not None and completion_tokens is not None else None)

            if all_finish_reasons and all(r is not None for r in all_finish_reasons):
                truncated = any(r == 'length' for r in all_finish_reasons)
                finish_reason = 'length' if truncated else all_finish_reasons[-1]
            else:
                truncated = None
                finish_reason = None

            results.append({
                'step_labels': all_step_labels,
                'inputs': input_text,
                'outputs': all_outputs,
                'prefix_score': full_prefix_score,
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': total_tokens,
                'finish_reason': finish_reason,
                'finish_reasons': all_finish_reasons,
                'truncated': truncated,
            })

        return results
    
    
    def predict_correctness_batch_sequential_scaling(self, questions: list[str], prefix_steps_batch: list[list[str]]) -> list[dict]:
        """
        Predict correctness for a batch of questions and reasoning steps using sequential scaling.
        
        Args:
            questions: List of questions to evaluate
            prefix_steps_batch: List of reasoning steps for each question
            
        Returns:
            List of dictionaries containing correctness scores and detailed info
        """
        # Process all examples in the batch
        inputs = [self.process_example(question, prefix_steps) 
                 for question, prefix_steps in zip(questions, prefix_steps_batch)]
        
        input_prompts = inputs
        
        n = self.sampling_params.n
        self.sampling_params.stop = ['Is the solution correct?']
        self.sampling_params.max_tokens = self.max_gen_tokens - 10
        self.sampling_params.logits_processors = []
        
        logger.info("Generating up to {} tokens for {} rounds".format(self.sampling_params.max_tokens, self.n_thinking_rounds))
        
        # Generate multiple thinking rounds
        for round in range(self.n_thinking_rounds):
            cot_outputs = self.llm.generate(inputs, self.sampling_params, use_tqdm=False)
            
            # Add trigger phrases between rounds except for last round
            if round < self.n_thinking_rounds - 1:
                inputs = [input + output.outputs[0].text.strip() + "\n\n" + self.trigger_phrases[round] 
                         for input, output in zip(inputs, cot_outputs)]
                inputs = [input.replace('</think>', '').replace(self.tokenizer.eos_token, '') 
                         for input in inputs]
        
        # Setup for final decision generation
        predecision_string = 'Is the solution correct?'
        self.correct_token = ' Yes'
        self.incorrect_token = ' No'
        multiple_choice_processor = MultipleChoiceLogitsProcessor(
            tokenizer=self.tokenizer, 
            choices=[self.correct_token, self.incorrect_token]
        )
        
        self.sampling_params.stop = []
        self.sampling_params.max_tokens = 1
        self.sampling_params.logits_processors = [multiple_choice_processor]

        # Prepare inputs for final decision
        predecision_input_ids = []
        for i, batch_outputs in enumerate(cot_outputs):
            input_ids = self.tokenizer(inputs[i], add_special_tokens=False).input_ids
            predecision_string_ids = self.tokenizer(predecision_string, add_special_tokens=False).input_ids
            
            for output in batch_outputs.outputs:
                output_ids = [token_id for token_id in output.token_ids]
                combined_ids = input_ids + output_ids
                
                # Add predecision string if not already present
                if predecision_string_ids[-3:] != output_ids[-3:]:
                    combined_ids += predecision_string_ids
                    
                predecision_input_ids.append(combined_ids)
        
        # Generate final decisions
        final_decisions = self.llm.generate(
            prompt_token_ids=predecision_input_ids, 
            sampling_params=self.sampling_params, 
            use_tqdm=False
        )
        
        # Process results
        results = []
        output_idx = 0
        
        for i, (input_text, cot_output) in enumerate(zip(inputs, cot_outputs)):
            all_prefix_scores = []
            all_step_labels = []
            all_outputs = []
            
            for j in range(n):
                cot_text = cot_output.outputs[j].text
                final_decision = final_decisions[output_idx].outputs[0].text
                final_decision_logprobs = final_decisions[output_idx].outputs[0].logprobs
                
                # Extract scores from logprobs
                step_scores = self._extract_score_from_logprobs(
                    final_decision_logprobs, final_decision, prefix_steps_batch[i]
                )
                
                if all(score == -1 for score in step_scores):
                    logger.warning("Warning: No correctness scores found")
                
                # Convert final decision to step labels
                assert final_decision.strip() in [self.correct_token.strip(), self.incorrect_token.strip()], \
                    f"Final decision is not in {self.correct_token} or {self.incorrect_token}: {final_decision.strip()}"
                
                step_labels = [1 if final_decision.strip() == self.correct_token.strip() else 0]
                
                all_prefix_scores.append(step_scores[-1] if step_scores else -1)
                all_step_labels.append(step_labels)
                output = input_text[input_text.find('<think>'):] + '\n' + cot_text + '\n' + final_decision
                all_outputs.append(output)
                
                output_idx += 1
            
            if not all_prefix_scores:
                all_prefix_scores = [-1]
                
            if not all_step_labels:
                all_step_labels = [None]
             
            full_prefix_score = np.mean(all_prefix_scores)

            info = {
                'step_labels': all_step_labels, 
                'inputs': input_prompts[i],
                'outputs': all_outputs,
                'prefix_score': full_prefix_score,
            }
            
            results.append(info)
                    
        return results
    
    
