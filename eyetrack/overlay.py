"""What the recorder shows you: a head-locked SteamVR overlay (or a desktop preview).

The overlay is a flat plane `distance_m` in front of the headset, locked to your
head. A dot at (yaw, pitch) is drawn where that direction hits the plane, so the
recorded label is exactly the direction you were asked to look.
"""
import ctypes
import math
import os
import sys
import tempfile
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT_BAND_DEG = 7.0   # extra space above the dot area for the prompt text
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
        self.font = _load_font(max(14, geo.tex_w // 32))

    def render(self, text, target, dot_scale=1.0):
        g = self.geo
        img = Image.new("RGBA", (g.tex_w, g.tex_h), (0, 0, 0, 255))  # solid black
        draw = ImageDraw.Draw(img)
        if text:
            self._draw_text(draw, text)
        if target is not None:
            x, y = g.to_px(*g.plane_xy(*target))
            r_out = g.deg_to_px(0.8) * dot_scale
            r_in = max(2.0, g.deg_to_px(0.22))
            draw.ellipse([x - r_out, y - r_out, x + r_out, y + r_out], outline=(255, 70, 70, 255),
                         width=max(2, int(r_out * 0.25)))
            draw.ellipse([x - r_in, y - r_in, x + r_in, y + r_in], fill=(255, 255, 255, 255))
        return img

    def _draw_text(self, draw, text):
        g = self.geo
        max_w = g.tex_w * 0.92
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
        band_px = g.deg_to_px(TEXT_BAND_DEG)
        y = max(6, (band_px - line_h * len(lines)) / 2)
        for line in lines:
            w = draw.textlength(line, font=self.font)
            draw.text(((g.tex_w - w) / 2, y), line, font=self.font, fill=(240, 240, 240, 255))
            y += line_h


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


BACKDROP_WIDTH_M = 6.0      # big enough to fill the whole headset view
BACKDROP_DISTANCE_M = 1.05  # just behind the prompt panel


class SteamVRDisplay:
    """Head-locked SteamVR overlay on a solid black backdrop. SteamVR must already be running."""

    def __init__(self, geo, key="claude.eyetrack.recorder"):
        import openvr
        self.openvr = openvr
        openvr.init(openvr.VRApplication_Overlay)
        self.system = openvr.VRSystem()
        self.ovr = openvr.IVROverlay()
        self.handle = self.ovr.createOverlay(key, "Eye Tracking Recorder")
        self.ovr.setOverlayWidthInMeters(self.handle, geo.width_m)
        m = openvr.HmdMatrix34_t()
        for i in range(3):
            for j in range(4):
                m.m[i][j] = 1.0 if i == j else 0.0
        m.m[1][3] = geo.center_y_m   # shift up so straight-ahead lines up with yaw=0, pitch=0
        m.m[2][3] = -geo.d           # in front of the headset
        self.ovr.setOverlayTransformTrackedDeviceRelative(self.handle, openvr.k_unTrackedDeviceIndex_Hmd, m)
        self.ovr.showOverlay(self.handle)
        self._use_raw = True
        self._tmp = os.path.join(tempfile.gettempdir(), "claude_eyetrack_overlay.png")
        # solid black backdrop filling the view, so the prompts are all you see
        self.backdrop = self.ovr.createOverlay(key + ".backdrop", "Eye Tracking Recorder Backdrop")
        self.ovr.setOverlayWidthInMeters(self.backdrop, BACKDROP_WIDTH_M)
        b = openvr.HmdMatrix34_t()
        for i in range(3):
            for j in range(4):
                b.m[i][j] = 1.0 if i == j else 0.0
        b.m[2][3] = -BACKDROP_DISTANCE_M
        self.ovr.setOverlayTransformTrackedDeviceRelative(self.backdrop, openvr.k_unTrackedDeviceIndex_Hmd, b)
        try:
            self.ovr.setOverlaySortOrder(self.backdrop, 0)
            self.ovr.setOverlaySortOrder(self.handle, 1)
        except Exception:
            pass
        self._upload(self.backdrop, Image.new("RGBA", (16, 16), (0, 0, 0, 255)))
        self.ovr.showOverlay(self.backdrop)

    def show(self, img):
        self._upload(self.handle, img)

    def _upload(self, handle, img):
        if self._use_raw:
            try:
                data = img.tobytes()  # RGBA
                buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
                self.ovr.setOverlayRaw(handle, ctypes.cast(buf, ctypes.c_void_p), img.width, img.height, 4)
                return
            except Exception as exc:  # fall back to file upload if the binding differs
                print(f"[overlay] raw upload failed ({exc}); using file upload instead")
                self._use_raw = False
        path = self._tmp if handle == getattr(self, "handle", None) else self._tmp + ".bg.png"
        img.save(path)
        self.ovr.setOverlayFromFile(handle, path)

    def poll(self):
        """False when SteamVR asks us to quit."""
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
            for h in (getattr(self, "backdrop", None), self.handle):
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
