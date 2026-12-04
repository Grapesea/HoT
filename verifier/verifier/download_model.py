"""Explicit model download: python3 -m verifier.download_model [--output-dir PATH]."""
import argparse
from pathlib import Path

if __package__:
    from .config import DEFAULT_MODEL, DEFAULT_MODEL_PATH
else:
    # Also support python3 verifier/download_model.py from the project root.
    from config import DEFAULT_MODEL, DEFAULT_MODEL_PATH


def download_model(output_dir=None, *, model=DEFAULT_MODEL, revision=None):
    """Download the full model repository into the local inference directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError('Install the download dependency first: python3 -m pip install huggingface_hub') from exc
    target = Path(DEFAULT_MODEL_PATH if output_dir is None else output_dir).expanduser().resolve()
    downloaded = snapshot_download(repo_id=model, local_dir=str(target), revision=revision)
    return Path(downloaded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=None,
                        help=f'Local weights directory (default: {DEFAULT_MODEL_PATH}; relative overrides use the current directory)')
    parser.add_argument('--model', default=DEFAULT_MODEL,
                        help=f'Hugging Face model repository (default: {DEFAULT_MODEL})')
    parser.add_argument('--revision', default=None,
                        help='Optional repository revision or commit hash')
    args = parser.parse_args(argv)
    target = Path(DEFAULT_MODEL_PATH if args.output_dir is None else args.output_dir).expanduser().resolve()
    print(f'Downloading {args.model} to {target}', flush=True)
    downloaded = download_model(target, model=args.model, revision=args.revision)
    print(f'Model downloaded to: {downloaded}')


if __name__ == '__main__':
    main()
