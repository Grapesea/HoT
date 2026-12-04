"""Shared defaults for the current local ThinkPRM integration."""
from copy import deepcopy
from pathlib import Path


DEFAULT_MODEL = 'launch/ThinkPRM-1.5B'
MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = str(MODULE_DIR / 'models' / 'ThinkPRM-1.5B')
DEFAULT_CACHE_PATH = str(MODULE_DIR / 'cache' / 'scores.jsonl')
DEFAULT_AGGREGATIONS = {'weighted_voting': 'product', 'best_of_n': 'min'}
# Initial per-GPU budgets for BF16/FP16 inference, in GiB; override after profiling.
THINKPRM_GPU_MEMORY_GB = {'ThinkPRM-1.5B': 6.0, 'ThinkPRM-7B': 20.0, 'ThinkPRM-14B': 40.0}


def resolve_config(config=None):
    """Use module-local defaults; resolve explicit relative paths from the cwd."""
    resolved = deepcopy(config or {})
    defaults = {
        'verifier': {'model': DEFAULT_MODEL},
        'runtime': {'engine': 'vllm', 'model_path': DEFAULT_MODEL_PATH,
                    'max_model_len': 8192, 'tensor_parallel_size': 1,
                    'enable_prefix_caching': True, 'gpu_memory_gb': None},
        'generation': {'max_new_tokens': 2048, 'temperature': 0.0,
                       'n_verify': 1, 'seed': 0, 'decision_temperature': 1.0},
        'selection': {'method': 'weighted_voting'},
    }
    for section, values in defaults.items():
        target = resolved.setdefault(section, {})
        for key, value in values.items():
            target.setdefault(key, value)
    resolved.setdefault('scoring', {})
    resolved.setdefault('cache_path', DEFAULT_CACHE_PATH)
    model_path = resolved['runtime']['model_path']
    if model_path:
        resolved['runtime']['model_path'] = str(Path(model_path).expanduser().resolve())
    if resolved['cache_path']:
        resolved['cache_path'] = str(Path(resolved['cache_path']).expanduser().resolve())
    return resolved
