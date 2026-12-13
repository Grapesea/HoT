import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from commaqa.models.siliconflow_generator import SiliconFlowGenerator


class FakeResponse:
    status_code = 200
    ok = True
    text = ""

    def json(self):
        return {"choices": [{"message": {"content": "The answer is (b)."}}]}


class SiliconFlowGeneratorTests(unittest.TestCase):
    def test_chat_completion_request_and_response(self):
        generator = SiliconFlowGenerator(api_key="test-key", max_length=32)
        with mock.patch("commaqa.models.siliconflow_generator.requests.post", return_value=FakeResponse()) as post:
            output = generator.generate_text_sequence("Q: Test?\nA:")

        self.assertEqual(output[0][0], "The answer is (b).")
        _, kwargs = post.call_args
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"]["model"], "Qwen/Qwen3-8B")
        self.assertFalse(kwargs["json"]["enable_thinking"])
        self.assertEqual(kwargs["json"]["max_tokens"], 32)

    def test_missing_api_key_is_actionable(self):
        generator = SiliconFlowGenerator()
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "SILICONFLOW_API_KEY"):
                generator.generate_text_sequence("Q: Test?\nA:")

    def test_reads_configuration_from_env_file_without_overriding_process_env(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "SILICONFLOW_API_KEY=file-key\n"
                "SILICONFLOW_BASE_URL=https://example.invalid/v1\n"
                "SILICONFLOW_MODEL=Qwen/Test\n"
                "IR_SILICONFLOW_TIMEOUT=12\n"
                "IR_SILICONFLOW_MAX_RETRIES=3\n",
                encoding="utf-8",
            )
            with mock.patch("commaqa.models.siliconflow_generator.ENV_FILE", env_path):
                with mock.patch.dict(os.environ, {"SILICONFLOW_API_KEY": "process-key"}, clear=True):
                    generator = SiliconFlowGenerator()
                    self.assertEqual(generator._get_api_key(), "process-key")

        self.assertEqual(generator.api_key, None)
        self.assertEqual(generator.api_base, "https://example.invalid/v1")
        self.assertEqual(generator.model_name, "Qwen/Test")
        self.assertEqual(generator.timeout, 12)
        self.assertEqual(generator.max_retries, 3)

    def test_model_token_limit_can_be_overridden_for_local_endpoint(self):
        with mock.patch.dict(os.environ, {"IR_MODEL_TOKENS_LIMIT": "3600"}, clear=False):
            generator = SiliconFlowGenerator(max_length=32, model_tokens_limit=30000)
        self.assertEqual(generator.model_tokens_limit, 3600)


if __name__ == "__main__":
    unittest.main()
