"""Make robosuite render on an EGL device this Slurm job can actually use.

robosuite (renderers/context/egl_context.py) takes the EGL device whose index equals CUDA_VISIBLE_DEVICES. On
multi-GPU nodes EGL's device order need not match that, and MuJoCo then aborts the whole process (no Python error).
pin() tries each EGL device in a throw-away subprocess (render a tiny scene), then makes robosuite use the first one
that works. Call it before creating any LIBERO / robosuite environment.
"""
import os
import subprocess
import sys

PROBE = r"""
import sys
import egl_pin
egl_pin.use_device(int(sys.argv[1]))
from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim
sim = MjSim.from_xml_string("<mujoco><worldbody><light pos='0 0 3'/><geom type='sphere' size='0.1'/>"
                            "<camera name='c' pos='0 -1 0.5' xyaxes='1 0 0 0 0.5 1'/></worldbody></mujoco>")
sim.add_render_context(MjRenderContextOffscreen(sim, device_id=-1))
img = sim.render(32, 32, camera_name="c")
assert img.shape[:2] == (32, 32)
print("render ok")
"""


def use_device(index):
    """Replace robosuite's EGL display choice with EGL device `index`."""
    from mujoco.egl import egl_ext as EGL
    from OpenGL import error
    from robosuite.renderers.context import egl_context as ec

    def display_on(device_id=0):
        dev = EGL.eglQueryDevicesEXT()[index]
        display = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, dev, None)
        if display != EGL.EGL_NO_DISPLAY and EGL.eglGetError() == EGL.EGL_SUCCESS:
            try:
                ok = EGL.eglInitialize(display, None, None)
            except error.GLError:
                return EGL.EGL_NO_DISPLAY
            if ok == EGL.EGL_TRUE and EGL.eglGetError() == EGL.EGL_SUCCESS:
                return display
        return EGL.EGL_NO_DISPLAY

    ec.create_initialized_egl_device_display = display_on


def pin():
    from mujoco.egl import egl_ext as EGL
    n = len(EGL.eglQueryDevicesEXT())
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.abspath(__file__)),
                                                       os.environ.get("PYTHONPATH", "")]))
    for i in range(n):
        r = subprocess.run([sys.executable, "-c", PROBE, str(i)], env=env, capture_output=True, text=True)
        if r.returncode == 0 and "render ok" in r.stdout:
            use_device(i)
            print(f"EGL: rendering on device {i} of {n} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})",
                  flush=True)
            return i
        err = (r.stderr.strip().splitlines() or [""])[-1]
        print(f"EGL: device {i} of {n} failed (exit {r.returncode}): {err[:200]}", flush=True)
    raise RuntimeError("no EGL device can render on this node")
