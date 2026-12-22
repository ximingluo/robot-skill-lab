# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Draw playback information over the MuJoCo scene.

    +------------------------------------------------------------------------+
    | MuJoCo Replay                     +----------------------------------+ |
    | running  1x  12.35s  scene 1/3    | EFFORT          Any limit 120 ms | |
    | F forces off  ? help  contacts 4  | Joint        Value Peak Limit ms | |
    |                                   | FL_hip_joint   2.31 5.62       0 | |
    |                                   | FL_calf_joint -8.42 9.30      20 | |
    |                                   +----------------------------------+ |
    |                                                                        |
    | Space/B pause   R/Y reset   P/L3 speed   Esc quit                      |
    | J/Back panel    Tab/Start page                                         |
    +------------------------------------------------------------------------+

JointMonitor samples every physics step. Hiding the panel or switching between
effort, position, and velocity preserves peaks and cumulative time at the limits.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate, pairwise

import glfw
import mujoco as mj

from ..diagnostics import JointMonitor
from ..replay import Replay
from .controls import Controls

# Panel colors
_BACKGROUND = (0.035, 0.069, 0.099, 0.93)
_ACCENT = (0.19, 0.82, 0.89, 1.0)
_ROW_ALTERNATE = (0.12, 0.21, 0.28, 0.55)
_LIMIT_BACKGROUND = (0.49, 0.12, 0.16, 0.85)
_BAR_BACKGROUND = (0.21, 0.31, 0.37, 1.0)
_TEXT = (0.94, 0.97, 1.0)

# Joint utilization
_NORMAL = (0.24, 0.83, 0.58, 1.0)
_WARNING = (1.0, 0.73, 0.24, 1.0)
_CRITICAL = (1.0, 0.33, 0.32, 1.0)


@dataclass
class Overlay:
    """Playback status, keyboard help and a paged joint monitor."""

    title: str
    controls: Controls
    monitor: JointMonitor | None
    status: Callable[[mj.MjData], str] | None
    show_panel: bool = True
    show_help: bool = False
    page: int = 0

    def update(self, events: set[int]) -> None:
        """Handle display-only shortcuts."""
        if glfw.KEY_J in events:
            self.show_panel = not self.show_panel
        if glfw.KEY_TAB in events:
            self.page += 1
        if glfw.KEY_SLASH in events:
            self.show_help = not self.show_help

    def draw(
        self,
        context: mj.MjrContext,
        viewport: mj.MjrRect,
        replay: Replay,
        playback_speed: float,
        show_contact_forces: bool,
    ) -> None:
        """Render the selected panels after the 3D scene."""
        status = self._status_text(replay, playback_speed, show_contact_forces)
        mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_TOPLEFT, viewport, status, "", context)
        if self.show_panel and self.monitor is not None:
            _draw_panel(context, viewport, self.monitor, self.page)
        if self.show_help:
            help_text = _help_text(self.controls, replay.num_scenes, self.monitor is not None)
            mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_BOTTOMLEFT, viewport, help_text, "", context)

    def _status_text(self, replay: Replay, playback_speed: float, show_contact_forces: bool) -> str:
        state = f"running  {playback_speed:g}x" if playback_speed else "paused"
        lines = [
            self.title,
            f"{state}  {replay.data.time:.2f}s  scene {replay.scene + 1}/{replay.num_scenes}",
            f"F forces {'on' if show_contact_forces else 'off'}   ? help   contacts {replay.data.ncon}",
        ]
        if self.controls.ranges is not None:
            vx, vy, wz = self.controls.command
            device = "pad on" if self.controls.gamepad_id is not None else "pad off"
            lines.append(f"{device}   {self.controls.command_source}  {vx:+.2f} {vy:+.2f} m/s  {wz:+.2f} rad/s")
        if self.status is not None:
            lines.append(self.status(replay.data))
        return "\n".join(lines)


def _panel_page(monitor: JointMonitor, page: int, rows_per_page: int) -> tuple[int, str, range]:
    """Page through all joints before switching to the next measurement."""
    joint_ids = range(len(monitor.names))
    num_sections = math.ceil(len(joint_ids) / rows_per_page)
    metric_id, section_id = divmod(page, num_sections)
    metric_id %= len(monitor.pages)
    title = monitor.pages[metric_id].upper()
    if num_sections > 1:
        title += f"  {section_id + 1}/{num_sections}"
    start = section_id * rows_per_page
    return metric_id, title, joint_ids[start : start + rows_per_page]


def _draw_panel(context: mj.MjrContext, viewport: mj.MjrRect, monitor: JointMonitor, page: int) -> None:
    """Anchor the joint table at the top right, below the status text on narrow windows."""
    # -- size the panel for the visible joints
    margin = 18
    top = margin if viewport.width >= 800 else 128
    width = min(400, viewport.width // 2 + 20)
    row_height = context.charHeight + 12
    header_height = 2 * row_height
    rows_per_page = (viewport.height - top - margin - header_height) // row_height
    if width < 310 or viewport.height - top < header_height + row_height or not monitor.names:
        return
    metric_id, title, joint_ids = _panel_page(monitor, page, max(1, rows_per_page))
    height = header_height + len(joint_ids) * row_height
    left = viewport.width - margin - width
    bottom = viewport.height - top - height

    mj.mjr_rectangle(mj.MjrRect(left, bottom, width, height), *_BACKGROUND)
    mj.mjr_rectangle(mj.MjrRect(left, bottom, 4, height), *_ACCENT)

    # Give the joint name the space left by the three numeric columns.
    numeric_widths = (67, 65, 72)
    name_width = width - 6 - sum(numeric_widths)
    columns = tuple(accumulate((name_width, *numeric_widths), initial=left + 6))

    summary = f"Any limit   {monitor.any_seconds[metric_id] * 1000:.0f} ms"
    y = viewport.height - top - row_height
    _draw_row(context, y, (columns[0], columns[1], columns[-1]), (title, summary))
    y -= row_height
    _draw_row(context, y, columns, ("Joint", "Value", "Peak", "Limit ms"))

    for joint_id in joint_ids:
        y -= row_height
        _draw_joint(context, y, columns, monitor, metric_id, joint_id)


def _draw_joint(
    context: mj.MjrContext, y: int, columns: tuple[int, ...], monitor: JointMonitor, metric_id: int, joint_id: int
) -> None:
    left, value_x, _, limit_x, right = columns
    name_width = value_x - left
    row_height = context.charHeight + 12

    if joint_id % 2 == 0:
        mj.mjr_rectangle(mj.MjrRect(left - 1, y, right - left + 1, row_height), *_ROW_ALTERNATE)

    limit_time_ms = monitor.seconds[metric_id, joint_id] * 1000
    if limit_time_ms:
        mj.mjr_rectangle(mj.MjrRect(limit_x, y, right - limit_x, row_height), *_LIMIT_BACKGROUND)

    name = monitor.names[joint_id]
    value = monitor.values[metric_id, joint_id]
    low, high = monitor.bounds[metric_id, joint_id]
    cells = (
        _fit_name(context, name, name_width - 6),
        f"{value:.2f}",
        f"{monitor.peak[metric_id, joint_id]:.2f}",
        f"{limit_time_ms:.0f}" if math.isfinite(low) or math.isfinite(high) else "--",
    )
    _draw_row(context, y, columns, cells)
    _draw_bar(left + 8, y + 1, name_width - 18, metric_id, value, low, high)


def _draw_row(context: mj.MjrContext, y: int, columns: tuple[int, ...], cells: tuple[str, ...]) -> None:
    for (left, right), text in zip(pairwise(columns), cells, strict=True):
        rect = mj.MjrRect(left, y, right - left, context.charHeight + 8)
        mj.mjr_label(rect, mj.mjtFont.mjFONT_NORMAL, text, 0, 0, 0, 0, *_TEXT, context)


def _fit_name(context: mj.MjrContext, name: str, width: int) -> str:
    """Keep both ends of joint names so limb prefixes and joint suffixes remain visible."""
    while len(name) > 3 and sum(context.charWidth[ord(c)] for c in name) > width:
        mid = len(name) // 2
        name = name[: mid - 1] + "~" + name[mid + 1 :]
    return name


def _draw_bar(x: int, y: int, width: int, metric_id: int, value: float, low: float, high: float) -> None:
    """Show position within its range or utilization of the active directional limit."""
    if metric_id == JointMonitor.POSITION:
        if not math.isfinite(high - low) or high <= low:
            return
        fraction = (value - low) / (high - low)
        color = _ACCENT if 0 < fraction < 1 else _CRITICAL
        offset = round((width - 4) * min(max(fraction, 0), 1))
        length = 4
    else:
        limit = high if value >= 0 else -low
        if not math.isfinite(limit) or limit <= 0:
            return
        fraction = abs(value) / limit
        color = _utilization_color(fraction)
        offset = 0
        length = round(width * min(fraction, 1))
    mj.mjr_rectangle(mj.MjrRect(x, y, width, 3), *_BAR_BACKGROUND)
    if length:
        mj.mjr_rectangle(mj.MjrRect(x + offset, y, length, 3), *color)


def _utilization_color(fraction: float) -> tuple[float, float, float, float]:
    """Warn before a joint reaches the limit used for duration measurements."""
    if fraction >= 0.9:
        return _CRITICAL
    if fraction >= 0.7:
        return _WARNING
    return _NORMAL


def _help_text(controls: Controls, scenes: int, has_monitor: bool) -> str:
    help_lines = [
        "Space/B pause   R/Y reset   P/L3 speed   Esc quit",
        "V C/D-pad view   Up Down/right stick pitch   Mouse rotate/zoom",
        "F/R3 contact forces   ? help",
    ]
    if scenes > 1:
        help_lines.append("Z T/LB RB scene")
    if has_monitor:
        help_lines.append("J/Back panel   Tab/Start page")
    if controls.ranges is not None:
        help_lines.extend(["WASD/left stick move   QE/right stick turn   X stop", "Ctrl/LT fine   RT max"])
        if controls.cruise_speed is not None:
            help_lines.append("G/A auto forward")
    return "\n".join(help_lines)
