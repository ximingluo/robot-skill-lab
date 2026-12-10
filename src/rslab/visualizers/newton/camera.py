# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive camera controls for Newton GL playback."""

import math
import time

import warp as wp
from pyglet.math import Vec3

from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg, ManagerTermBase


class _OrbitControls:
    """Mouse controls for one Newton GL window."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.last_click = None
        self.tracked_body_idx = None
        self.world_offset = Vec3()
        viewer.renderer.window.push_handlers(self)

    def on_mouse_press(self, x, y, button, modifiers):
        from pyglet.window import mouse

        viewer = self.viewer
        if button != mouse.RIGHT or viewer._fullscreen_image_active or viewer.gui.should_ignore_mouse_input():
            self.last_click = None
            return

        now = time.monotonic()
        previous = self.last_click
        self.last_click = (now, x, y)
        if previous is None:
            return
        last_time, last_x, last_y = previous
        if now - last_time > 0.4 or math.hypot(x - last_x, y - last_y) > 5:
            return

        self.last_click = None
        self._track_body_at(x, y)
        return True

    def _track_body_at(self, x: float, y: float) -> None:
        viewer = self.viewer
        if not viewer.gui.start_picking_from_screen(x, y, viewer._to_framebuffer_coords):
            return
        try:
            body_idx = int(viewer.picking.pick_body.numpy()[0])
            if body_idx < 0:
                return
            self.tracked_body_idx = body_idx
            self.world_offset = Vec3()
            # Newton draws each world at an optional offset from its physics pose in body_q.
            if viewer.world_offsets is not None:
                world_idx = int(viewer.model.body_world.numpy()[body_idx])
                if 0 <= world_idx < len(viewer.world_offsets):
                    self.world_offset = Vec3(*viewer.world_offsets.numpy()[world_idx])
            viewer.camera.look_at(self.target())
        finally:
            # An active Newton pick applies a drag force. Camera tracking only needs the body ID.
            viewer.picking.release()

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        from pyglet.window import mouse

        viewer = self.viewer
        if buttons == mouse.LEFT and not viewer._fullscreen_image_active and not viewer.gui.should_ignore_mouse_input():
            # Delegate to Newton's orbit gesture, including its configured mouse sensitivity.
            viewer.gui.handle_mouse_drag(x, y, dx, dy, mouse.MIDDLE, viewer._to_framebuffer_coords)
            return True

    def target(self):
        pose = wp.to_torch(self.viewer._last_state.body_q)[self.tracked_body_idx]
        return Vec3(*pose[:3].tolist()) + self.world_offset


class FollowRobotCamera(ManagerTermBase):
    """Track the first robot until a double-click selects another body."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # Pyglet holds bound handlers weakly. Keep them alive for each window.
        self._controls = {}

    def __call__(self, env: ManagerBasedEnv, env_ids, asset_name: str = "robot"):
        for visualizer in env.sim.visualizers:
            viewer = getattr(visualizer, "_viewer", None)
            if viewer is None or not hasattr(viewer, "_fullscreen_image_active") or viewer.gui is None:
                continue
            if viewer not in self._controls:
                if viewer.gui.is_available:
                    viewer.gui.ui.io.set_ini_filename(None)
                self._controls[viewer] = _OrbitControls(viewer)
            controls = self._controls[viewer]
            if controls.tracked_body_idx is not None and viewer._last_state is not None:
                target = controls.target()
            else:
                target = Vec3(*env.scene[asset_name].data.root_pos_w.torch[0].tolist())
            # Translate the eye and orbit pivot together to preserve the user's angle and zoom.
            viewer.camera.translate(target - viewer.camera.pivot)
