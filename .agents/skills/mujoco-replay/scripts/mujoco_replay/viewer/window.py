# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run a MuJoCo replay in a standalone GLFW window."""

import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import glfw
import mujoco as mj
import numpy as np

from ..diagnostics import JointMonitor
from ..replay import Replay
from .controls import Controls
from .overlay import Overlay


def play(
    replay: Replay,
    title: str = "MuJoCo Replay",
    controls: Controls | None = None,
    follow: str | None = None,
    distance: float | None = None,
    monitor: JointMonitor | None = None,
    status: Callable[[mj.MjData], str] | None = None,
) -> None:
    """Play the current simulation state on the main thread of a standalone process.

    Args:
        replay: Initialized task after reset.
        title: Window title and first line of the overlay.
        controls: Optional mapping from keyboard and gamepad axes to commands.
        follow: Name of the body to track. Defaults to a free camera.
        distance: Initial camera distance [m]. Defaults to the model setting.
        monitor: Joint statistics sampled at the physics rate, even when hidden.
        status: Return additional ASCII text for the overlay.
    """
    controls = controls or Controls()
    playback = _Playback(replay, controls, monitor)
    camera = _Camera(replay, follow, distance)
    overlay = Overlay(title, controls, monitor, status)
    scene = mj.MjvScene(replay.model, maxgeom=max(2000, replay.model.ngeom * 3))
    options = mj.MjvOption()
    contact_force_flag = mj.mjtVisFlag.mjVIS_CONTACTFORCE

    with _window(title, replay.model) as (window, context):
        glfw.set_key_callback(window, controls.key_callback)
        glfw.set_scroll_callback(window, camera.scroll_callback)

        last_time = time.monotonic()
        while not glfw.window_should_close(window):
            # -- process input events
            glfw.poll_events()
            events = controls.poll()
            if glfw.KEY_ESCAPE in events:
                break

            if glfw.KEY_F in events:
                options.flags[contact_force_flag] = not options.flags[contact_force_flag]

            # -- advance playback
            now = time.monotonic()
            elapsed = min(now - last_time, 0.1)
            last_time = now
            scene_delta = (glfw.KEY_T in events) - (glfw.KEY_Z in events)
            if glfw.KEY_R in events or (scene_delta and replay.num_scenes > 1):
                playback.reset((replay.scene + scene_delta) % replay.num_scenes)
                camera.recenter()
                elapsed = 0.0

            playback.advance(elapsed, events)
            camera.update(window, scene, events, controls.camera_pitch_input, elapsed)
            overlay.update(events)

            # -- render the scene and overlays
            width, height = glfw.get_framebuffer_size(window)
            if not width or not height:
                glfw.wait_events_timeout(0.05)
                continue
            viewport = mj.MjrRect(0, 0, width, height)
            mj.mjv_updateScene(replay.model, replay.data, options, None, camera.view, mj.mjtCatBit.mjCAT_ALL, scene)
            mj.mjr_render(viewport, scene, context)
            overlay.draw(context, viewport, replay, playback.playback_speed, options.flags[contact_force_flag])
            glfw.swap_buffers(window)


@contextmanager
def _window(title: str, model: mj.MjModel) -> Iterator[tuple[object, mj.MjrContext]]:
    """Release the renderer before destroying its OpenGL context."""
    with ExitStack() as resources:
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed.")
        resources.callback(glfw.terminate)
        window = glfw.create_window(1280, 800, title, None, None)
        if not window:
            raise RuntimeError("GLFW could not create the MuJoCo window.")
        resources.callback(glfw.destroy_window, window)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
        resources.callback(context.free)
        yield window, context


@dataclass
class _Playback:
    """Convert elapsed wall time into whole physics steps, retaining the fractional remainder."""

    replay: Replay
    controls: Controls
    monitor: JointMonitor | None
    paused: bool = False
    speed_index: int = 0
    time_accumulator: float = 0.0

    _speeds = (1.0, 0.5, 0.25, 0.1)

    @property
    def playback_speed(self) -> float:
        return 0.0 if self.paused else self._speeds[self.speed_index]

    def reset(self, scene: int) -> None:
        self.time_accumulator = 0.0
        self.controls.clear()
        self.replay.reset(scene)
        if self.monitor is not None:
            self.monitor.reset()

    def advance(self, elapsed: float, events: set[int]) -> None:
        if glfw.KEY_P in events:
            self.speed_index = (self.speed_index + 1) % len(self._speeds)
        if glfw.KEY_SPACE in events:
            self.paused = not self.paused

        # Discard paused wall time, including the frame that resumes playback.
        if self.paused or glfw.KEY_SPACE in events:
            self.time_accumulator = 0.0
            return

        self.time_accumulator += elapsed * self.playback_speed
        timestep = self.replay.model.opt.timestep
        while self.time_accumulator >= timestep:
            self.replay.step(self.controls.command)
            self.time_accumulator -= timestep
            if self.monitor is not None:
                self.monitor.sample()
            if self.replay.is_done():
                self.paused = True
                self.controls.clear()
                self.time_accumulator = 0.0
                break


class _Camera:
    """Smooth translation independently of body orientation and user-controlled orbit."""

    _views = ((145, -22), (90, -22), (0, -22), (90, -89))

    def __init__(self, replay: Replay, follow: str | None, distance: float | None) -> None:
        self.model = replay.model
        self.view = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model, self.view)
        self.view_index = 0
        self.cursor_pos = None
        self.zoom = 0.0
        self.target = replay.data.body(follow).xpos if follow else None
        if distance is not None:
            self.view.distance = distance
        if self.target is not None:
            self.view.azimuth, self.view.elevation = self._views[self.view_index]
            self.recenter()

    def recenter(self) -> None:
        if self.target is not None:
            self.view.lookat[:] = self.target

    def scroll_callback(self, window: object, dx: float, dy: float) -> None:
        self.zoom -= 0.05 * dy

    def update(
        self, window: object, scene: mj.MjvScene, events: set[int], camera_pitch_input: float, elapsed: float
    ) -> None:
        view_delta = (glfw.KEY_C in events) - (glfw.KEY_V in events)
        if view_delta:
            self.view_index = (self.view_index + view_delta) % len(self._views)
            self.view.azimuth, self.view.elevation = self._views[self.view_index]

        cursor_pos = np.array(glfw.get_cursor_pos(window))
        if self.cursor_pos is not None and glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            dx, dy = (cursor_pos - self.cursor_pos) / max(1, glfw.get_window_size(window)[1])
            mj.mjv_moveCamera(self.model, mj.mjtMouse.mjMOUSE_ROTATE_V, dx, dy, scene, self.view)
        self.cursor_pos = cursor_pos

        if self.zoom:
            mj.mjv_moveCamera(self.model, mj.mjtMouse.mjMOUSE_ZOOM, 0, self.zoom, scene, self.view)
            self.zoom = 0.0

        self.view.elevation = np.clip(self.view.elevation + camera_pitch_input * elapsed * 50, -89, 89)

        # Smooth translation independently of the user-controlled camera angles.
        if self.target is not None:
            self.view.lookat[:] += (self.target - self.view.lookat) * (1 - np.exp(-12 * elapsed))
