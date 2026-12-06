"""Launch the typed drawer experiment using the current Python environment."""
import os
import runpy
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('HARNESS_GPU_PERCEPTION', '1')
# Set __EGL_VENDOR_LIBRARY_FILENAMES externally if the host needs a vendor override.
runpy.run_path(str(Path(__file__).with_name('run_typed_drawer_task.py')), run_name='__main__')