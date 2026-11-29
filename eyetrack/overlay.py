"""What the recorder shows you: a SteamVR prompt panel on a black backdrop (or a desktop preview).

The panel is a flat plane `distance_m` in front of you, placed when the session
starts and then fixed in the room. A dot at (yaw, pitch) is drawn where that
direction hits the plane; the recorder converts it to the direction relative to
your head at each frame, so small head movements don't spoil the labels.
"""
import math
import os
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT_BAND_DEG = 0.0   # text is drawn inside the dot area, near the middle
MARGIN_DEG = 6.0


class Geometry:
    def __init__(self, distance_m, max_yaw_deg, max_pitch_deg, texture_width_px):
        self.d = distance_m
        self.half_w = distance_m * math.tan(math.radians(max_yaw_deg + MARGIN_DEG))
        self.top = distance_m * math.tan(math.radians(max_pitch_deg + MARGIN_DEG + TEXT_BAND_DEG))
        self.bottom = -distance_m * math.tan(math.radians(max_pitch_deg + MARGIN_DEG))
        self.width_m = 2 * self.half_w
        self.height_m = self.top - self.bottom
        self.tex_w = int(texture_width_px)
        self.tex_h = int(round(self.tex_w * self.height_m / self.width_m))
        self.px_per_m = self.tex_w / self.width_m
        # plane centre is offset vertically (text band on top), handled in the transform
        self.center_y_m = (self.top + self.bottom) / 2

    def plane_xy(self, yaw_deg, pitch_deg):
        """Metres on the plane (x right, y up), relative to straight ahead."""
        return self.d * math.tan(math.radians(yaw_deg)), self.d * math.tan(math.radians(pitch_deg))

    def to_px(self, x_m, y_m):
        return (x_m + self.half_w) * self.px_per_m, (self.top - y_m) * self.px_per_m

    def deg_to_px(self, deg):
        return self.d * math.tan(math.radians(deg)) * self.px_per_m


def _load_font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class Renderer:
    def __init__(self, geo):
        self.geo = geo
        self.font = _load_font(max(14, geo.tex_w // 30))
        self.big = _load_font(max(20, geo.tex_w // 16))

    def render(self, text, target, dot_scale=1.0, countdown=None):
        g = self.geo
        img = Image.new("RGBA", (g.tex_w, g.tex_h), (0, 0, 0, 255))  # solid black
        draw = ImageDraw.Draw(img)
        if text or countdown:
            # near eye level, on the opposite side of the dot so they never overlap
            above = target is None or target[1] <= 3.0
            self._draw_text(draw, text or "", 10.0 if above else -10.0, countdown)
        if target is not None:
            x, y = g.to_px(*g.plane_xy(*target))
            r_out = g.deg_to_px(0.8) * dot_scale
            r_in = max(2.0, g.deg_to_px(0.22))
            draw.ellipse([x - r_out, y - r_out, x + r_out, y + r_out], outline=(255, 70, 70, 255),
                         width=max(2, int(r_out * 0.25)))
            draw.ellipse([x - r_in, y - r_in, x + r_in, y + r_in], fill=(255, 255, 255, 255))
        return img

    def _draw_text(self, draw, text, pitch_deg, countdown=None):
        g = self.geo
        max_w = g.tex_w * 0.7
        words, lines, cur = text.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if draw.textlength(trial, font=self.font) <= max_w:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        line_h = self.font.size * 1.25 if hasattr(self.font, "size") else 18
        big_h = (self.big.size * 1.3 if hasattr(self.big, "size") else 28) if countdown else 0
        total = line_h * len(lines) + big_h
        _, cy = g.to_px(0.0, g.d * math.tan(math.radians(pitch_deg)))
        y = cy - total / 2
        for line in lines:
            w = draw.textlength(line, font=self.font)
            draw.text(((g.tex_w - w) / 2, y), line, font=self.font, fill=(240, 240, 240, 255))
            y += line_h
        if countdown:
            font = self.big if countdown[:1].isdigit() else self.font
            w = draw.textlength(countdown, font=font)
            draw.text(((g.tex_w - w) / 2, y + 4), countdown, font=font, fill=(255, 210, 90, 255))


# ---------------------------------------------------------------------- displays
class NullDisplay:
    """No output (automated tests)."""

    def show(self, img):
        pass

    def poll(self):
        return True

    def close(self):
        pass


class DesktopDisplay:
    """Preview the session on your monitor (no headset needed)."""

    def __init__(self):
        import cv2
        self.cv2 = cv2

    def show(self, img):
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        frame = np.array(Image.alpha_composite(bg, img).convert("RGB"))[:, :, ::-1]
        self.cv2.imshow("Recorder preview (Q to stop)", frame)

    def poll(self):
        return (self.cv2.waitKey(1) & 0xFF) not in (ord("q"), 27)

    def close(self):
        self.cv2.destroyAllWindows()


BACKDROP_WIDTH_M = 14.0     # huge, so black fills the whole view
BACKDROP_DISTANCE_M = 2.5   # head-locked, drawn underneath the prompt panel


def _mat34_to_np(m):
    """openvr HmdMatrix34_t -> (3x3 rotation, 3-vector position)."""
    rows = m.m if hasattr(m, "m") else m
    a = np.array([[rows[i][j] for j in range(4)] for i in range(3)], dtype=float)
    return a[:, :3], a[:, 3]


def _np_to_mat34(openvr, rot, pos):
    m = openvr.HmdMatrix34_t()
    for i in range(3):
        for j in range(3):
            m.m[i][j] = float(rot[i, j])
        m.m[i][3] = float(pos[i])
    return m


class SteamVRDisplay:
    """Prompt panel fixed in the room (placed in front of you at the start), on a solid
    black head-locked backdrop. SteamVR must already be running.

    Because the panel stays still while your head may move a little, every frame's
    label is converted into the direction of the dot relative to your head (see
    head_angles), and the head pose is recorded too.
    """

    def __init__(self, geo, key="claude.eyetrack.recorder"):
        import openvr
        self.openvr = openvr
        self.geo = geo
        openvr.init(openvr.VRApplication_Overlay)
        self.system = openvr.VRSystem()
        self.ovr = openvr.IVROverlay()
        self.universe = openvr.TrackingUniverseStanding
        self._tmp = os.path.join(tempfile.gettempdir(), "claude_eyetrack_overlay")
        self._flip = 0
        self.head_rot, self.head_pos = np.eye(3), np.zeros(3)
        self.pose_valid = False

        # ---- black backdrop (head-locked, always behind everything we draw)
        self.backdrop = self.ovr.createOverlay(key + ".backdrop", "Eye Tracking Recorder Backdrop")
        self.ovr.setOverlayWidthInMeters(self.backdrop, BACKDROP_WIDTH_M)
        self.ovr.setOverlayTransformTrackedDeviceRelative(
            self.backdrop, openvr.k_unTrackedDeviceIndex_Hmd,
            _np_to_mat34(openvr, np.eye(3), np.array([0.0, 0.0, -BACKDROP_DISTANCE_M])))
        self._upload(self.backdrop, Image.new("RGBA", (16, 16), (0, 0, 0, 255)), name="bg")

        # ---- prompt panel, fixed in the room in front of where you're looking now
        self.handle = self.ovr.createOverlay(key, "Eye Tracking Recorder")
        self.ovr.setOverlayWidthInMeters(self.handle, geo.width_m)
        for _ in range(50):                      # wait (up to ~1 s) for a valid headset pose
            if self.update_pose():
                break
            time.sleep(0.02)
        fwd = -self.head_rot[:, 2]
        heading = math.atan2(-fwd[0], -fwd[2])   # yaw only, so the panel stays upright
        c, s_ = math.cos(heading), math.sin(heading)
        self.panel_rot = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
        self.panel_origin = self.head_pos.copy()  # "straight ahead" point is measured from here
        centre = self.panel_origin + self.panel_rot @ np.array([0.0, geo.center_y_m, -geo.d])
        self.ovr.setOverlayTransformAbsolute(self.handle, self.universe,
                                             _np_to_mat34(openvr, self.panel_rot, centre))
        try:
            self.ovr.setOverlaySortOrder(self.backdrop, 0)
            self.ovr.setOverlaySortOrder(self.handle, 10)
        except Exception:
            pass
        self.ovr.showOverlay(self.backdrop)
        self.ovr.showOverlay(self.handle)

    # ------------------------------------------------------------------ pose
    def _get_poses(self):
        o = self.openvr
        n = o.k_unMaxTrackedDeviceCount
        for call in (lambda: self.system.getDeviceToAbsoluteTrackingPose(self.universe, 0, n),
                     lambda: self.system.getDeviceToAbsoluteTrackingPose(self.universe, 0),
                     lambda: self.system.getDeviceToAbsoluteTrackingPose(self.universe, 0, (o.TrackedDevicePose_t * n)())):
            try:
                poses = call()
                if poses is not None:
                    return poses
            except TypeError:
                continue
        return None

    def update_pose(self):
        try:
            poses = self._get_poses()
            pose = poses[self.openvr.k_unTrackedDeviceIndex_Hmd]
            if not pose.bPoseIsValid:
                return False
            self.head_rot, self.head_pos = _mat34_to_np(pose.mDeviceToAbsoluteTracking)
            self.pose_valid = True
            return True
        except Exception:
            return False

    def head_angles(self, target):
        """(yaw, pitch) of a panel target, as seen from where the head is NOW (degrees)."""
        if target is None or not hasattr(self, "panel_rot"):
            return target
        x, y = self.geo.plane_xy(*target)
        world = self.panel_origin + self.panel_rot @ np.array([x, y, -self.geo.d])
        v = self.head_rot.T @ (world - self.head_pos)
        yaw = math.degrees(math.atan2(v[0], -v[2]))
        pitch = math.degrees(math.atan2(v[1], math.hypot(v[0], v[2])))
        return yaw, pitch

    def head_pose_fields(self):
        """Head position (m, relative to the session start) and yaw/pitch/roll (deg) for the labels."""
        if not self.pose_valid:
            return {}
        r = self.panel_rot.T @ self.head_rot          # head orientation relative to the panel
        yaw = math.degrees(math.atan2(-r[0, 2], r[2, 2]))       # forward = -z column
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1, 2]))))
        roll = math.degrees(math.atan2(r[1, 0], r[1, 1]))
        d = self.panel_rot.T @ (self.head_pos - self.panel_origin)
        return {"head_yaw_deg": round(yaw, 3), "head_pitch_deg": round(pitch, 3),
                "head_roll_deg": round(roll, 3), "head_x_m": round(d[0], 4),
                "head_y_m": round(d[1], 4), "head_z_m": round(d[2], 4)}

    # ------------------------------------------------------------------ drawing
    def show(self, img):
        self._upload(self.handle, img)

    def _upload(self, handle, img, name=None):
        # Upload via a PNG file. Alternate between two file names so SteamVR always
        # reloads the new image instead of reusing a cached one.
        if name is None:
            self._flip ^= 1
            name = f"panel{self._flip}"
        path = f"{self._tmp}_{name}.png"
        img.save(path, compress_level=1)
        self.ovr.setOverlayFromFile(handle, path)

    def poll(self):
        """Refreshes the head pose; False when SteamVR asks us to quit."""
        self.update_pose()
        try:
            ev = self.openvr.VREvent_t()
            while self.system.pollNextEvent(ev):
                if ev.eventType == self.openvr.VREvent_Quit:
                    return False
        except Exception:
            pass
        return True

    def close(self):
        try:
            for h in (getattr(self, "handle", None), getattr(self, "backdrop", None)):
                if h is not None:
                    try:
                        self.ovr.destroyOverlay(h)
                    except Exception:
                        pass
        finally:
            self.openvr.shutdown()


# ---------------------------------------------------------------------- audio cues
def beep(freq=880, ms=150):
    def _go():
        if sys.platform == "win32":
            import winsound
            winsound.Beep(int(freq), int(ms))
        else:
            print("\a", end="", flush=True)
    threading.Thread(target=_go, daemon=True).start()


class Voice:
    """Spoken prompts using the Windows built-in voice (no downloads). Silent on other systems.

    One hidden PowerShell process is kept open, so speaking starts without delay.
    A new line interrupts whatever is still being said.
    """

    def __init__(self, rate=1):
        self.proc = None
        if sys.platform != "win32":
            return
        import subprocess
        script = ("Add-Type -AssemblyName System.Speech; "
                  "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.Rate = {int(rate)}; "
                  "while (($l = [Console]::In.ReadLine()) -ne $null) { "
                  "$s.SpeakAsyncCancelAll(); if ($l.Length -gt 0) { [void]$s.SpeakAsync($l) } }")
        try:
            self.proc = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                                         stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, text=True, creationflags=0x08000000)
        except OSError:
            self.proc = None

    def say(self, text):
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.write(text.replace("\n", " ") + "\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
            self.proc = None
