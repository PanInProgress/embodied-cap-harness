import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embodied_cap_harness.runtime.model_mailbox import request
from embodied_cap_harness.runtime.command_executor import CommandStopped
from test_stream_bridge import module


class ModelMailboxTests(unittest.TestCase):
    def test_response_and_wait_receipt_are_retained(self):
        with tempfile.TemporaryDirectory() as root:
            def respond():
                source=next(Path(root).glob('*.request.json'))
                source.with_name(source.name.replace('.request.','.response.')).write_text('{"content":"ok"}')
            self.assertEqual(request(root,{},checkpoint=respond)['content'],'ok')
            state=json.loads(next(Path(root).glob('*.state.json')).read_text())
            self.assertEqual(state['status'],'received')
            self.assertTrue(list(Path(root).glob('*.response.json')))

    def test_cancellation_precedes_consuming_late_reply(self):
        with tempfile.TemporaryDirectory() as root:
            def cancel():
                source=next(Path(root).glob('*.request.json'))
                source.with_name(source.name.replace('.request.','.response.')).write_text('{"content":"late"}')
                raise CommandStopped('cell expired')
            with self.assertRaises(CommandStopped):request(root,{},checkpoint=cancel)
            self.assertFalse(list(Path(root).glob('*.request.json')))
            self.assertEqual(json.loads(next(Path(root).glob('*.state.json')).read_text())['status'],'cancelled')

    def test_timeout_marks_request_cancelled(self):
        with tempfile.TemporaryDirectory() as root:
            with patch('embodied_cap_harness.runtime.model_mailbox.time.monotonic',side_effect=[0,2]):
                with self.assertRaisesRegex(TimeoutError,'local_model_relay_timeout'):
                    request(root,{},seconds=1,checkpoint=lambda:None)
            self.assertFalse(list(Path(root).glob('*.request.json')))

    def test_bridge_quarantines_response_cancelled_during_generation(self):
        bridge=module('mailbox_stream_bridge')
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/('a'*32+'.request.json');path.write_text('{}')
            class Input:
                def readline(self):
                    (Path(root)/('a'*32+'.state.json')).write_text('{"status":"cancelled"}')
                    return json.dumps(dict(uid='a'*32,response={'content':'late'}))+'\n'
            out=io.StringIO();bridge.exchange(path,Input(),out)
            self.assertFalse(list(Path(root).glob('*.response.json')))
            self.assertTrue(list(Path(root).glob('*.late_response.json')))
            self.assertEqual(json.loads(out.getvalue().splitlines()[-1])['type'],'discarded')
