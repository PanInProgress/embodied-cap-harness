import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embodied_cap_harness.runtime.credentials import model_key,temporary_model_key
from test_stream_bridge import module


class CloudDirectTests(unittest.TestCase):
    def test_memory_key_overrides_fallback_and_scope_is_restored(self):
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'old-test-key'}):
            with temporary_model_key('temporary-test-key'):
                self.assertEqual(model_key(),'temporary-test-key')
                self.assertEqual(os.environ['DASHSCOPE_API_KEY'],'old-test-key')
            self.assertEqual(model_key(),'old-test-key')

    def test_memory_key_clears_after_error(self):
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'fallback-test-key'}):
            with self.assertRaises(RuntimeError):
                with temporary_model_key('temporary-test-key'):raise RuntimeError('test')
            self.assertEqual(model_key(),'fallback-test-key')
        with self.assertRaises(ValueError):
            with temporary_model_key(' '):pass

    def test_cloud_child_environment_has_no_key_or_mailbox(self):
        launcher=module('run_cloud_direct')
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'synthetic','HARNESS_MODEL_MAILBOX':'unused'}):
            env=launcher.child_environment()
            self.assertNotIn('DASHSCOPE_API_KEY',env)
            self.assertNotIn('HARNESS_MODEL_MAILBOX',env)
            self.assertEqual(env['MUJOCO_GL'],'egl')
            self.assertIn('nvidia_egl',env['LD_LIBRARY_PATH'])

    def test_local_launcher_sends_key_only_by_stdin(self):
        launcher=module('local_start_cloud_direct')
        reply=SimpleNamespace(returncode=0,stdout='{"pid":42,"credential_mode":"stdin_process_memory"}',stderr='')
        with temporary_model_key('synthetic-in-memory-key'),patch.object(launcher.subprocess,'run',return_value=reply) as call:
            self.assertEqual(launcher.start('test-host','/root/candidate','/python')['pid'],42)
            argv=call.call_args.args[0];kwargs=call.call_args.kwargs
            self.assertNotIn('synthetic-in-memory-key',str(argv))
            self.assertNotIn('synthetic-in-memory-key',str(kwargs['env']))
            self.assertEqual(kwargs['input'],'synthetic-in-memory-key\n')

    def test_render_backend_failure_is_fatal_but_search_failure_is_not(self):
        validator=module('validate_localization_only')
        self.assertTrue(validator.rendering_failure('ImportError: Cannot initialize a EGL device display'))
        self.assertTrue(validator.rendering_failure('EGLError: EGL_BAD_DISPLAY'))
        self.assertFalse(validator.rendering_failure('no visible target'))
