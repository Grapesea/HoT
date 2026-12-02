"""Lazy, local-only bridge to the official ThinkPRM package."""
from __future__ import annotations
import gc
import math
import os
from pathlib import Path
from .config import resolve_config, THINKPRM_GPU_MEMORY_GB


def _gpu_memory_utilization(config):
    """Convert the ThinkPRM per-GPU GiB budget into vLLM's device fraction."""
    runtime = config['runtime']
    budget = runtime.get('gpu_memory_gb')
    if budget is None:
        model_name = config['verifier']['model'].rsplit('/', 1)[-1]
        if model_name not in THINKPRM_GPU_MEMORY_GB:
            raise ValueError('Unknown ThinkPRM size; set runtime.gpu_memory_gb explicitly')
        budget = THINKPRM_GPU_MEMORY_GB[model_name]
    if (isinstance(budget, bool) or not isinstance(budget, (int, float))
            or not math.isfinite(budget) or budget <= 0):
        raise ValueError('runtime.gpu_memory_gb must be a positive finite number in GiB')
    parallel = runtime['tensor_parallel_size']
    if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
        raise ValueError('runtime.tensor_parallel_size must be a positive integer')
    try:
        import torch
    except ImportError as exc:
        raise ImportError('Install the ThinkPRM GPU inference dependencies before loading the model') from exc
    if not torch.cuda.is_available() or torch.cuda.device_count() < parallel:
        raise RuntimeError('Not enough visible CUDA GPUs for runtime.tensor_parallel_size')
    # CUDA_VISIBLE_DEVICES determines the local device indices used by vLLM.
    totals = [torch.cuda.get_device_properties(i).total_memory for i in range(parallel)]
    if len(set(totals)) != 1:
        raise ValueError('GiB budgets require equal-capacity GPUs for tensor parallelism')
    fraction = budget * (1024 ** 3) / totals[0]
    if fraction > 1:
        raise ValueError('runtime.gpu_memory_gb exceeds the total memory of each GPU')
    return fraction


def load_official(config, factory=None):
    config = resolve_config(config)
    runtime = config.get('runtime', {})
    generation = config.get('generation', {})
    if runtime.get('engine', 'vllm') != 'vllm':
        raise ValueError('Only the official vLLM backend is supported')
    model_path = Path(runtime.get('model_path', ''))
    if not runtime.get('model_path') or not model_path.is_dir():
        raise FileNotFoundError(f'Local ThinkPRM weights directory does not exist: {model_path}; set runtime.model_path to an existing directory, downloads are disabled')
    if not (model_path / 'config.json').is_file():
        raise FileNotFoundError('Local model directory must contain config.json')
    n = generation.get('n_verify', 1)
    temperature = generation.get('temperature', 0.0)
    max_tokens = generation.get('max_new_tokens', 2048)
    context = runtime.get('max_model_len', 8192)
    if n < 1 or max_tokens < 1 or max_tokens >= context or temperature < 0:
        raise ValueError('Invalid verification generation budget')
    if n > 1 and temperature == 0:
        raise ValueError('n_verify > 1 requires temperature > 0')
    memory_utilization = _gpu_memory_utilization(config)
    if factory is None:
        # Disabled to preserve the Harness's shared HF state; re-enable only for a dedicated offline process.
        # os.environ['HF_HUB_OFFLINE'] = '1'
        # os.environ['TRANSFORMERS_OFFLINE'] = '1'
        try:
            from .third_party.ThinkPRM.prm import ThinkPRM
        except ImportError as exc:
            raise ImportError('Install the inference dependencies required by verifier/third_party/ThinkPRM in your GPU environment') from exc
        factory = ThinkPRM
    model = factory(
        model_name_or_path=str(model_path.resolve()), max_length=context,
        max_gen_tokens=max_tokens, n=n, temperature=temperature,
        seed=generation.get('seed', 0),
        decision_temperature=generation.get('decision_temperature', 1.0),
        enable_prefix_caching=runtime.get('enable_prefix_caching', True),
        tensor_parallel_size=runtime.get('tensor_parallel_size', 1),
        gpu_memory_utilization=memory_utilization,
    )
    # Official __init__ sets sampling max_tokens to context length instead.
    model.sampling_params.max_tokens = max_tokens
    return model


def release_references():
    gc.collect()
    # Avoid importing torch in offline/common workflows.
    import sys
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
