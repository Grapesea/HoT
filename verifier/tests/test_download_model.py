import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from verifier.download_model import download_model, main


class DownloadModelTests(unittest.TestCase):
    def test_default_download_path_matches_inference(self):
        from verifier.config import resolve_config
        target = Path(resolve_config()['runtime']['model_path']).resolve()
        downloader = Mock(return_value=str(target))
        with patch.dict('sys.modules', {'huggingface_hub': SimpleNamespace(snapshot_download=downloader)}):
            downloaded = download_model()
        downloader.assert_called_once_with(repo_id='launch/ThinkPRM-1.5B', local_dir=str(target), revision=None)
        self.assertEqual(downloaded, target)

    def test_explicit_download_path_model_and_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            target = (Path(directory) / 'custom model').resolve()
            downloader = Mock(return_value=str(target))
            with patch.dict('sys.modules', {'huggingface_hub': SimpleNamespace(snapshot_download=downloader)}):
                downloaded = download_model(target, model='example/model', revision='commit-hash')
            downloader.assert_called_once_with(repo_id='example/model', local_dir=str(target), revision='commit-hash')
            self.assertEqual(downloaded, target)

    def test_download_from_another_working_directory(self):
        import os
        from verifier.config import DEFAULT_MODEL_PATH
        previous_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                downloader = Mock(return_value=DEFAULT_MODEL_PATH)
                with patch.dict('sys.modules', {'huggingface_hub': SimpleNamespace(snapshot_download=downloader)}):
                    download_model()
                    self.assertEqual(downloader.call_args.kwargs['local_dir'], DEFAULT_MODEL_PATH)
                    download_model('custom/weights')
                    self.assertEqual(downloader.call_args.kwargs['local_dir'], str(Path.cwd() / 'custom' / 'weights'))
                with patch('verifier.download_model.download_model') as cli_download:
                    with redirect_stdout(io.StringIO()):
                        main([])
                    cli_download.assert_called_once_with(Path(DEFAULT_MODEL_PATH), model='launch/ThinkPRM-1.5B', revision=None)
            finally:
                os.chdir(previous_directory)

    def test_cli_defaults_and_path_override(self):
        from verifier.config import DEFAULT_MODEL_PATH
        for argv, expected_path in (([], Path(DEFAULT_MODEL_PATH)),
                                    (['--output-dir', 'custom/weights'], Path('custom/weights').resolve())):
            with self.subTest(argv=argv):
                with patch('verifier.download_model.download_model', return_value=expected_path) as downloader:
                    with redirect_stdout(io.StringIO()):
                        main(argv)
                downloader.assert_called_once_with(expected_path, model='launch/ThinkPRM-1.5B', revision=None)

    def test_dependency_is_optional_and_has_install_hint(self):
        with patch.dict('sys.modules', {'huggingface_hub': None}):
            with self.assertRaisesRegex(ImportError, 'pip install huggingface_hub'):
                download_model()

    def test_download_failure_is_not_reported_as_success(self):
        downloader = Mock(side_effect=OSError('network unavailable'))
        with patch.dict('sys.modules', {'huggingface_hub': SimpleNamespace(snapshot_download=downloader)}):
            with self.assertRaisesRegex(OSError, 'network unavailable'):
                download_model()


if __name__ == '__main__':
    unittest.main()
