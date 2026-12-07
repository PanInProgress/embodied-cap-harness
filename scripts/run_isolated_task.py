"""Run the existing CloseDrawer plan with a key supplied on stdin, never argv."""
import os
from pathlib import Path
import runpy
import sys


def main():
    key = sys.stdin.readline().strip()
    if not key:
        raise ValueError('missing_model_key_on_stdin')
    os.environ['DASHSCOPE_API_KEY'] = key
    os.environ['HARNESS_POLICY_ISOLATION'] = 'process'
    del key
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples' / 'close_drawer.py'), run_name='__main__')


if __name__ == '__main__':
    main()
