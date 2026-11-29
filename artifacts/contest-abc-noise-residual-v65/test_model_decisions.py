"""Offline regression cases for the reported empty/truncated completion failure."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent/'official-sdk'))
from contest_harness.errors import HarnessError
from contest_harness.round import ModelReceipt
from contest_harness.cli import fail
import model_decisions as md

VALID = '{"family":"clean_polish","reason":"Use the conservative route."}'
PLANS = {'clean_polish': {'learning_rate': .0002}}
CONTEXT = dict(dataset='A', round=1, parent_validation={'macro_f1': .9}, plans=PLANS,
               previous_experiments=[], host_history=[])


def receipt(body=VALID, finish='stop', **message):
    return ModelReceipt('call-1', {'choices': [{'finish_reason': finish,
        'message': dict(content=body, **message)}],
        'usage': {'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150}})


class FakeRound:
    max_output_tokens = 1024
    def __init__(self, responses):
        self.responses = iter(responses); self.requests = []; self.call_ids = []
    def model(self, messages, **options):
        self.requests.append(dict(messages=messages, **options))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        result = ModelReceipt('call-' + str(len(self.requests)), result.response)
        self.call_ids.append(result.call_id)
        return result


class Decisions(unittest.TestCase):
    def assert_rejected(self, value, code):
        with self.assertRaises(HarnessError) as exc:
            md.parse_decision(value, PLANS)
        self.assertEqual(exc.exception.code, code)

    def test_empty_and_truncated_never_enter_json_parser(self):
        for body, finish, code in [(None, 'length', 'MODEL_REPLY_TRUNCATED'),
                ('', 'length', 'MODEL_REPLY_TRUNCATED'), (VALID, 'length', 'MODEL_REPLY_TRUNCATED'),
                ('{"family":', 'max_tokens', 'MODEL_REPLY_TRUNCATED'),
                (None, 'stop', 'MODEL_REPLY_EMPTY'), ('  ', 'stop', 'MODEL_REPLY_EMPTY')]:
            with self.subTest(body=body, finish=finish), patch.object(md.json, 'loads', side_effect=AssertionError('Parser reached')):
                self.assert_rejected(receipt(body, finish, reasoning_content=VALID), code)

    def test_complete_text_wrappers_and_exact_schema(self):
        for text in [VALID, VALID+'<|im_end|>', '```json\n'+VALID+'\n```',
                     '```json\n'+VALID+'\n```<|im_end|><|endoftext|>']:
            self.assertEqual(md.parse_decision(receipt(text), PLANS)['family'], 'clean_polish')
        for text in ['[]', '{"family":[],"reason":"ok"}', '{"family":"missing","reason":"ok"}',
                     '{"family":"retain_parent","reason":" "}',
                     '{"family":"retain_parent","reason":7}',
                     '{"family":"retain_parent","reason":"ok","extra":1}']:
            self.assert_rejected(receipt(text), 'MODEL_REPLY_SCHEMA')
        for text in [VALID+' trailing', '{"family":', VALID.replace('"reason":', '"family":"retain_parent","reason":')]:
            self.assert_rejected(receipt(text), 'MODEL_REPLY_JSON')

    def test_tool_refusal_and_response_shapes(self):
        self.assert_rejected(receipt(VALID, 'tool_calls', tool_calls=[{}]), 'MODEL_REPLY_FINISH')
        self.assert_rejected(receipt(VALID, 'content_filter'), 'MODEL_REPLY_FINISH')
        for response in [{}, {'choices': []}, {'choices': [{}]}, {'choices': [{}, {}]}]:
            self.assert_rejected(ModelReceipt('id', response), 'MODEL_REPLY_SCHEMA')

    def test_retry_once_then_success_and_preserve_receipts(self):
        rnd = FakeRound([receipt(None, 'length', reasoning_content='unfinished'), receipt()])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            path = Path(tmp)/'attempts.json'
            proposal, result, attempts = md.request_decision(rnd, CONTEXT, PLANS, path)
            self.assertEqual(json.loads(path.read_text()), attempts)
        self.assertEqual(rnd.call_ids, ['call-1', 'call-2'])
        self.assertEqual(result.call_id, 'call-2')
        self.assertEqual(proposal['family'], 'clean_polish')
        self.assertEqual(attempts[0]['error'], 'MODEL_REPLY_TRUNCATED')
        for request in rnd.requests:
            self.assertIs(request['enable_thinking'], False)
            self.assertEqual(request['response_format'], {'type':'json_object'})
            self.assertEqual(request['max_tokens'], 384)
        retry = json.loads(rnd.requests[1]['messages'][1]['content'])
        self.assertNotIn('host_history', retry)
        self.assertEqual(retry['plans'], PLANS)

    def test_two_invalid_replies_produce_structured_sdk_failure(self):
        rnd = FakeRound([receipt('', 'length'), receipt(None, 'length')])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(HarnessError) as exc:
                md.request_decision(rnd, CONTEXT, PLANS, Path(tmp)/'attempts.json')
            output = io.StringIO()
            fail(exc.exception, output)
        self.assertEqual(json.loads(output.getvalue()), {'type':'round_failed', 'error':'MODEL_REPLY_TRUNCATED'})
        self.assertEqual(len(rnd.requests), 2)

    def test_unknown_rpc_and_transport_failures_are_not_retried(self):
        for error in [HarnessError('RPC_OUTCOME_UNKNOWN'), TimeoutError('host timeout'),
                      HarnessError('MODEL_RECEIPT_INVALID')]:
            rnd = FakeRound([error, receipt()])
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(type(error)):
                md.request_decision(rnd, CONTEXT, PLANS, Path(tmp)/'attempts.json')
            self.assertEqual(len(rnd.requests), 1)

    def test_normal_call_and_host_limit(self):
        for limit, expected in [(64, 64), (8192, 384)]:
            rnd = FakeRound([receipt()]); rnd.max_output_tokens = limit
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
                md.request_decision(rnd, CONTEXT, PLANS, Path(tmp)/'attempts.json')
            self.assertEqual(len(rnd.requests), 1)
            self.assertEqual(rnd.requests[0]['max_tokens'], expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
