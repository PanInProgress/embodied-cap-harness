import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def module(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[1]/'scripts'/(name+'.py'))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class StreamBridgeTests(unittest.TestCase):
    def test_local_key_is_not_in_ssh_child_environment(self):
        relay=module('local_model_relay')
        with patch.dict('os.environ',{'DASHSCOPE_API_KEY':'synthetic-test-secret','PATH':'synthetic-path'}):
            env=relay.ssh_environment()
            self.assertNotIn('DASHSCOPE_API_KEY',env)
            self.assertEqual(env['PATH'],'synthetic-path')
    def test_stream_exchange_preserves_id_and_atomically_replies(self):
        bridge=module('mailbox_stream_bridge')
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/('a'*32+'.request.json');path.write_text(json.dumps({'messages':['synthetic']}))
            output=io.StringIO();reply=io.StringIO(json.dumps(dict(uid='a'*32,response={'content':'generated code'}))+'\n')
            bridge.exchange(path,reply,output)
            messages=[json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(messages[0]['uid'],'a'*32)
            self.assertEqual(messages[1]['type'],'ack')
            self.assertFalse(path.exists())
            self.assertEqual(json.loads((Path(root)/('a'*32+'.response.json')).read_text()),{'content':'generated code'})

    def test_disconnect_and_wrong_id_do_not_consume_request(self):
        bridge=module('mailbox_stream_bridge')
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/('a'*32+'.request.json');path.write_text('{}')
            with self.assertRaises(EOFError):bridge.exchange(path,io.StringIO(''),io.StringIO())
            self.assertTrue(path.exists())
            with self.assertRaises(ValueError):bridge.exchange(path,io.StringIO(json.dumps(dict(uid='b'*32,response={}))),io.StringIO())
            self.assertTrue(path.exists())
            self.assertFalse(list(Path(root).glob('*.response.json')))

    def test_interrupted_batch_does_not_relay_stale_requests(self):
        bridge=module('mailbox_stream_bridge')
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)/'model_mailbox';folder.mkdir()
            summary=Path(root)/'outputs/localization/latest_summary.json';summary.parent.mkdir(parents=True)
            summary.write_text(json.dumps([{'program_status':'interrupted','error':'TimeoutError: local_model_relay_timeout'}]))
            self.assertEqual(bridge.finished(folder,9),'interrupted')
            summary.write_text(json.dumps([{'program_status':'interrupted','error':'sensor failed'}]))
            self.assertIsNone(bridge.finished(folder,9))

    def test_mailbox_has_one_local_owner_across_transports(self):
        relay=module('local_model_relay')
        with tempfile.TemporaryDirectory() as root:
            with relay.relay_owner(root,'host','mailbox'):
                with self.assertRaisesRegex(RuntimeError,'another relay'):
                    with relay.relay_owner(root,'host','mailbox'):self.fail('second owner acquired')
            with relay.relay_owner(root,'host','mailbox'):pass
