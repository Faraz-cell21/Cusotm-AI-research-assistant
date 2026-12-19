import os
import unittest
from unittest.mock import Mock, patch

import httpx
from groq import BadRequestError

with patch.dict(os.environ, GROQ_API_KEY="test", GROQ_MODEL="test"):
    import main


def rejected(code="tool_use_failed"):
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.org"))
    return BadRequestError("Rejected", response=response, body={"error": {"code": code}})


@patch.object(main, "MAX_RETRIES", 2)
@patch.object(main.client.chat.completions, "create")
class RecoveryTests(unittest.TestCase):
    def test_corrective_retry(self, create):
        create.side_effect = [rejected(), "success"]
        messages = [{"role": "user", "content": "question"}]
        self.assertEqual(main.request_completion(messages), "success")
        self.assertEqual(len(messages), 1)
        self.assertIn("search_wikipedia", create.call_args.kwargs["messages"][-1]["content"])

    def test_other_bad_request(self, create):
        create.side_effect = rejected("invalid_model")
        with self.assertRaises(BadRequestError):
            main.request_completion([])
        create.assert_called_once()

    def test_partial_results(self, create):
        message = Mock()
        message.tool_calls = [Mock(id="1")]
        message.tool_calls[0].function.name = "calculate"
        message.tool_calls[0].function.arguments = '{"expression":"21*2"}'
        message.model_dump.return_value = {"role": "assistant"}
        create.side_effect = [Mock(choices=[Mock(message=message)]), rejected(), rejected()]
        notes = main.run_agent("double 21")
        self.assertIn("42", notes)
        self.assertIn("incomplete", notes)
        self.assertEqual(create.call_count, 3)

    def test_no_results(self, create):
        create.side_effect = rejected()
        self.assertIn("No evidence", main.run_agent("question"))
        self.assertEqual(create.call_count, 2)
