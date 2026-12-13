"""What the recorder shows you: a SteamVR prompt panel on a black backdrop (or a desktop preview).

The panel is a flat plane `distance_m` in front of you, fixed to the headset as in
Facet: it moves with your head, so a dot at (yaw, pitch), drawn where that direction
hits the plane, is always in the same direction from your head (Geometry.head_angles)
and a small head movement can't spoil a calibration.

The eyelid picture beside the prompt (in-between eyelid holds, guided slow blink) is ported from
Facet's eye tracking (app/Views/LidGuidePicture.cs, HeadsetOverlays.EyeRecord.cs DrawEyeText), and
so is the flicker-free image hand-over (app/Views/SharedTexture.cs, HeadsetOverlays.cs Present).
"""
import ctypes
import hashlib
import math
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT_BAND_DEG = 0.0   # text is drawn inside the dot area, near the middle
MARGIN_DEG = 6.0

TEXT_COLOUR = (240, 240, 240, 255)
ACCENT = (255, 210, 90, 255)           # the countdown and the eyelid picture's edge line
LID_COLOUR = (0x5A, 0x4A, 0x44, 255)   # the eyelid picture's lid (tests count its pixels)
LID_WHITE = (0xE8, 0xE8, 0xE8, 255)
LID_IRIS = (0x4A, 0x6F, 0x8F, 255)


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

    def head_angles(self, yaw_deg, pitch_deg):
        """Direction (yaw, pitch, degrees) from the head to a panel target: the panel is head-locked, d ahead,
        so this is Facet's EyeGeometry.HeadAngles of the dot's place on the plane."""
        x, y = self.plane_xy(yaw_deg, pitch_deg)
        return math.degrees(math.atan2(x, self.d)), math.degrees(math.atan2(y, math.hypot(x, self.d)))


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


def lid_words(lid):
    """The words under the eyelid picture: "open", "shut" or "NN% open"."""
    return "open" if lid >= 0.995 else "shut" if lid <= 0.005 else f"{round(lid * 100):.0f}% open"


def _quad(p0, c, p1, n=48):
    """Points along a quadratic Bezier curve from p0 to p1 with control point c."""
    out = []
    for i in range(n + 1):
        t = i / n
        a, b, d = (1 - t) ** 2, 2 * (1 - t) * t, t * t
        out.append((a * p0[0] + b * c[0] + d * p1[0], a * p0[1] + b * c[1] + d * p1[1]))
    return out


class Renderer:
    def __init__(self, geo):
        self.geo = geo
        self.font_px = max(14, geo.tex_w // 30)
        self.font = _load_font(self.font_px)
        self.big = _load_font(max(20, geo.tex_w // 16))
        self.small = _load_font(max(11, round(self.font_px * 0.75)))

    def render(self, text, target, dot_scale=1.0, countdown=None, lid=None):
        """The panel: the prompt text (with the eyelid picture on its left when lid, 0..1, is given) and the dot."""
        g = self.geo
        img = Image.new("RGBA", (g.tex_w, g.tex_h), (0, 0, 0, 255))  # solid black
        draw = ImageDraw.Draw(img)
        if text or countdown or lid is not None:
            # near eye level, on the opposite side of the dot so they never overlap
            above = target is None or target[1] <= 3.0
            self._draw_text(img, draw, text or "", 10.0 if above else -10.0, countdown, lid)
        if target is not None:
            x, y = g.to_px(*g.plane_xy(*target))
            r_out = g.deg_to_px(0.8) * dot_scale
            r_in = max(2.0, g.deg_to_px(0.22))
            draw.ellipse([x - r_out, y - r_out, x + r_out, y + r_out], outline=(255, 70, 70, 255),
                         width=max(2, int(r_out * 0.25)))
            draw.ellipse([x - r_in, y - r_in, x + r_in, y + r_in], fill=(255, 255, 255, 255))
        return img

    def _wrap(self, draw, text, max_w):
        lines = []
        for para in text.split("\n"):
            cur = ""
            for w in para.split():
                trial = (cur + " " + w).strip()
                if not cur or draw.textlength(trial, font=self.font) <= max_w:
                    cur = trial
                else:
                    lines.append(cur)
                    cur = w
            if cur:
                lines.append(cur)
        return lines

    def _draw_text(self, img, draw, text, pitch_deg, countdown=None, lid=None):
        g = self.geo
        block_w = g.tex_w * 0.7
        left = (g.tex_w - block_w) / 2
        width = block_w
        _, cy = g.to_px(0.0, g.d * math.tan(math.radians(pitch_deg)))
        if lid is not None:
            # Facet's 300 x 240 picture beside 40 px text, at this panel's text size
            pw = self.font_px * 7.5
            ph = pw * 0.8
            self._draw_lid(img, draw, (left, cy - ph / 2, pw, ph), lid)
            gap = self.font_px * 1.5
            left, width = left + pw + gap, block_w - pw - gap
        lines = self._wrap(draw, text, width)
        line_h = self.font.size * 1.25 if hasattr(self.font, "size") else 18
        big_h = (self.big.size * 1.3 if hasattr(self.big, "size") else 28) if countdown else 0
        total = line_h * len(lines) + big_h
        y = cy - total / 2
        for line in lines:
            w = draw.textlength(line, font=self.font)
            draw.text((left + (width - w) / 2, y), line, font=self.font, fill=TEXT_COLOUR)
            y += line_h
        if countdown:
            font = self.big if countdown[:1].isdigit() else self.font
            w = draw.textlength(countdown, font=font)
            draw.text((left + (width - w) / 2, y + 4), countdown, font=font, fill=ACCENT)

    def _draw_lid(self, img, draw, box, lid):
        """Facet's eyelid picture in box (left, top, width, height): an almond opening with its iris, the upper lid
        lowered to lid (1 relaxed open, 0 shut) with a bright edge line, and how open in words underneath."""
        lid = min(1.0, max(0.0, float(lid)))
        bl, bt, bw, bh = box
        s = bw / 300.0                       # Facet draws it 300 px wide
        label = lid_words(lid)
        lb = draw.textbbox((0, 0), label, font=self.small)
        label_h = lb[3] - lb[1]
        eye_h = bh - label_h - 10 * s
        top, bottom = bt, bt + eye_h
        # drawn three times larger on black, then scaled down, for smooth edges
        k = 3
        pad = 6 * s
        ox, oy = bl - pad, top - pad
        lw, lh = int(math.ceil((bw + 2 * pad) * k)), int(math.ceil((eye_h + 2 * pad) * k))

        def p(x, y):
            return (x - ox) * k, (y - oy) * k

        cx, mid = bl + bw / 2, (top + bottom) / 2
        almond = _quad(p(bl, mid), p(cx, top - eye_h * 0.35), p(bl + bw, mid)) \
            + _quad(p(bl + bw, mid), p(cx, bottom + eye_h * 0.35), p(bl, mid))[1:]
        inside = Image.new("RGBA", (lw, lh), LID_WHITE)
        d = ImageDraw.Draw(inside)
        r = eye_h * 0.42
        (x0, y0), (x1, y1) = p(cx - r, mid - r), p(cx + r, mid + r)
        d.ellipse([x0, y0, x1, y1], fill=LID_IRIS)
        (x0, y0), (x1, y1) = p(cx - r * 0.45, mid - r * 0.45), p(cx + r * 0.45, mid + r * 0.45)
        d.ellipse([x0, y0, x1, y1], fill=(0, 0, 0, 255))
        # the upper lid down to the level: just above the opening at 1, just below it at 0
        edge = top + (1 - lid) * (eye_h * 1.1) - eye_h * 0.05
        _, ey = p(bl, edge)
        if ey > 0:
            d.rectangle([0, 0, lw, ey], fill=LID_COLOUR)
        d.line([(0, ey), (lw, ey)], fill=ACCENT, width=max(1, round(8 * s * k)))
        mask = Image.new("L", (lw, lh), 0)
        ImageDraw.Draw(mask).polygon(almond, fill=255)
        layer = Image.new("RGBA", (lw, lh), (0, 0, 0, 255))
        layer.paste(inside, (0, 0), mask)
        ImageDraw.Draw(layer).line(almond + [almond[1]], fill=(255, 255, 255, 255), width=max(1, round(4 * s * k)),
                                   joint="curve")
        out_w, out_h = int(round(lw / k)), int(round(lh / k))
        img.paste(layer.resize((out_w, out_h), Image.Resampling.LANCZOS), (int(round(ox)), int(round(oy))))
        w = draw.textlength(label, font=self.small)
        draw.text((bl + (bw - w) / 2, bottom + 10 * s - lb[1]), label, font=self.small, fill=TEXT_COLOUR)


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


def to_bgra_premultiplied(img):
    """The image as premultiplied BGRA bytes, top row first (what SharedTexture and Facet's Present take)."""
    a = np.asarray(img.convert("RGBA"))
    if (a[..., 3] < 255).any():
        a = a.astype(np.uint16)
        a[..., :3] = (a[..., :3] * a[..., 3:4] + 127) // 255
        a = a.astype(np.uint8)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]]).tobytes()


def fingerprint(data):
    """A short digest of an image's bytes: the same picture is never sent twice."""
    return hashlib.blake2b(data, digest_size=16).digest()


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]


class _Desc(ctypes.Structure):   # D3D11_TEXTURE2D_DESC
    _fields_ = [("Width", ctypes.c_uint), ("Height", ctypes.c_uint), ("MipLevels", ctypes.c_uint),
                ("ArraySize", ctypes.c_uint), ("Format", ctypes.c_int), ("SampleCount", ctypes.c_uint),
                ("SampleQuality", ctypes.c_uint), ("Usage", ctypes.c_int), ("BindFlags", ctypes.c_uint),
                ("CPUAccessFlags", ctypes.c_uint), ("MiscFlags", ctypes.c_uint)]


def _slot(com, index, restype, *argtypes):
    """Method `index` of a COM object's vtable, callable with the object as its first argument."""
    address = ctypes.cast(com, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0][index]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(address)


class SharedTexture:
    """Two Direct3D 11 BGRA textures SteamVR reads directly (setOverlayTexture), used in turn.

    Ported from Facet (app/Views/SharedTexture.cs). Each update goes into the texture not on screen
    (UpdateSubresource, Flush) and that one is handed to SteamVR, so the compositor never samples a
    texture mid-copy: rewriting the one on screen flickered. Made with D3D11_RESOURCE_MISC_SHARED so the
    compositor can open them. Raises OSError when Direct3D 11 is not available.
    """

    # vtable slots: IUnknown QueryInterface 0, Release 2; ID3D11Device CreateTexture2D 5;
    # ID3D11DeviceContext UpdateSubresource 48, Flush 111; ID3D10Multithread SetMultithreadProtected 5
    _DRIVER_HARDWARE, _BGRA_SUPPORT, _SDK_VERSION = 1, 0x20, 7
    _FORMAT_B8G8R8A8, _BIND_SHADER_RESOURCE, _MISC_SHARED = 87, 8, 2

    def __init__(self, width, height):
        self.width, self.height = int(width), int(height)
        self.device, self.context = ctypes.c_void_p(), ctypes.c_void_p()
        self.textures = [ctypes.c_void_p(), ctypes.c_void_p()]
        self.current = 0
        if sys.platform != "win32":
            raise OSError("Direct3D 11 needs Windows.")
        create = ctypes.WinDLL("d3d11").D3D11CreateDevice
        create.restype = ctypes.c_long
        create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint,
                           ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
                           ctypes.POINTER(ctypes.c_void_p)]
        level = ctypes.c_int()
        hr = create(None, self._DRIVER_HARDWARE, None, self._BGRA_SUPPORT, None, 0, self._SDK_VERSION,
                    ctypes.byref(self.device), ctypes.byref(level), ctypes.byref(self.context))
        if hr < 0 or not self.device.value:
            raise OSError(f"Direct3D 11 device creation failed (0x{hr & 0xFFFFFFFF:08X}).")
        try:
            self._protect()
            desc = _Desc(self.width, self.height, 1, 1, self._FORMAT_B8G8R8A8, 1, 0, 0, self._BIND_SHADER_RESOURCE, 0,
                         self._MISC_SHARED)
            make = _slot(self.device, 5, ctypes.c_long, ctypes.POINTER(_Desc), ctypes.c_void_p,
                         ctypes.POINTER(ctypes.c_void_p))
            for t in self.textures:
                hr = make(self.device, ctypes.byref(desc), None, ctypes.byref(t))
                if hr < 0 or not t.value:
                    raise OSError(f"Direct3D 11 texture creation failed (0x{hr & 0xFFFFFFFF:08X}).")
            self._update = _slot(self.context, 48, None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p,
                                 ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint)
            self._flush = _slot(self.context, 111, None)
        except BaseException:
            self.close()
            raise

    def _protect(self):
        """Lets the runtime serialise calls on the device's context (SteamVR's client may use it while taking a texture)."""
        iid = _GUID(0x9B7E4E00, 0x342C, 0x4106, (ctypes.c_ubyte * 8)(0xA1, 0x9F, 0x4F, 0x27, 0x04, 0xF6, 0x89, 0xF0))
        mt = ctypes.c_void_p()
        query = _slot(self.device, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
        if query(self.device, ctypes.byref(iid), ctypes.byref(mt)) < 0 or not mt.value:
            return
        _slot(mt, 5, ctypes.c_int, ctypes.c_int)(mt, 1)
        _slot(mt, 2, ctypes.c_ulong)(mt)

    @property
    def handle(self):
        """The texture written last, to hand to SteamVR."""
        return self.textures[self.current].value

    def update(self, bgra):
        """Copies premultiplied BGRA pixels (top row first) into the texture not on screen and makes it current."""
        nxt = 1 - self.current
        self._update(self.context, self.textures[nxt], 0, None, bgra, self.width * 4, 0)
        self._flush(self.context)
        self.current = nxt

    def close(self):
        for p in (*self.textures, self.context, self.device):
            if p.value:
                _slot(p, 2, ctypes.c_ulong)(p)
                p.value = None


class OverlayPresenter:
    """Hands images to one SteamVR overlay, only when the picture changed (Facet's Present).

    Through SharedTexture when Direct3D 11 works, else setOverlayRaw (said once in the log). A picture
    the same as the last one sent is not sent again.
    """

    def __init__(self, ovr, handle, log=print, openvr=None, texture_factory=SharedTexture):
        if openvr is None:
            import openvr
        self.ovr, self.handle, self.log, self.openvr = ovr, handle, log, openvr
        self.texture_factory = texture_factory
        self.texture = None
        self.texture_failed = False
        self.last = None
        self._said = set()

    def _say_once(self, text):
        if text not in self._said:
            self._said.add(text)
            self.log(text)

    def present(self, img):
        """Sends img if it differs from the last picture sent; True when it was sent."""
        bgra = to_bgra_premultiplied(img)
        w, h = img.size
        key = (w, h, fingerprint(bgra))
        if key == self.last:
            return False
        if not self.texture_failed and (self.texture is None or (self.texture.width, self.texture.height) != (w, h)):
            if self.texture is not None:
                self.texture.close()
                self.texture = None
            try:
                self.texture = self.texture_factory(w, h)
            except OSError as exc:
                self.texture_failed = True
                self._say_once(f"The VR panel uses SetOverlayRaw instead of a shared texture: {exc}")
        o = self.openvr
        try:
            if self.texture is not None:
                self.texture.update(bgra)
                self.ovr.setOverlayTexture(self.handle, o.Texture_t(handle=self.texture.handle, eType=o.TextureType_DirectX,
                                                                    eColorSpace=o.ColorSpace_Auto))
            else:
                rgba = np.frombuffer(bgra, np.uint8).reshape(h, w, 4)[..., [2, 1, 0, 3]]
                self.ovr.setOverlayRaw(self.handle, (ctypes.c_ubyte * (w * h * 4)).from_buffer_copy(rgba.tobytes()), w, h, 4)
        except Exception as exc:   # SteamVR's overlay errors: say so once, try again with the next picture
            self._say_once(f"SteamVR did not take the panel image: {exc}")
            return False
        self.last = key
        return True

    def close(self):
        if self.texture is not None:
            self.texture.close()
            self.texture = None


class SteamVRDisplay:
    """Prompt panel fixed to the headset, on a solid black head-locked backdrop, as in Facet.
    SteamVR must already be running.

    The panel moves with your head, so a dot's direction from the head never changes while
    it is shown (head_angles) and a small head movement can't spoil the labels. The head
    pose relative to the session start is still recorded, for information.

    Images go to SteamVR through two Direct3D 11 textures used in turn (OverlayPresenter),
    and only when the picture changed, so the panel doesn't flicker.
    """

    def __init__(self, geo, key="claude.eyetrack.recorder", log=print):
        import openvr
        self.openvr = openvr
        self.geo = geo
        openvr.init(openvr.VRApplication_Overlay)
        self.system = openvr.VRSystem()
        self.ovr = openvr.IVROverlay()
        self.universe = openvr.TrackingUniverseStanding
        self.head_rot, self.head_pos = np.eye(3), np.zeros(3)
        self.pose_valid = False
        hmd = openvr.k_unTrackedDeviceIndex_Hmd

        # ---- black backdrop (head-locked, always behind everything we draw), uploaded once
        self.backdrop = self.ovr.createOverlay(key + ".backdrop", "Eye Tracking Recorder Backdrop")
        self.ovr.setOverlayWidthInMeters(self.backdrop, BACKDROP_WIDTH_M)
        self.ovr.setOverlayTransformTrackedDeviceRelative(
            self.backdrop, hmd, _np_to_mat34(openvr, np.eye(3), np.array([0.0, 0.0, -BACKDROP_DISTANCE_M])))
        black = (ctypes.c_ubyte * (16 * 16 * 4)).from_buffer_copy(bytes([0, 0, 0, 255]) * (16 * 16))
        self.ovr.setOverlayRaw(self.backdrop, black, 16, 16, 4)

        # ---- prompt panel, head-locked: straight ahead of the eyes, its centre center_y_m up
        self.handle = self.ovr.createOverlay(key, "Eye Tracking Recorder")
        self.ovr.setOverlayWidthInMeters(self.handle, geo.width_m)
        self.ovr.setOverlayTransformTrackedDeviceRelative(
            self.handle, hmd, _np_to_mat34(openvr, np.eye(3), np.array([0.0, geo.center_y_m, -geo.d])))
        try:
            self.ovr.setOverlayFlag(self.handle, openvr.VROverlayFlags_IsPremultiplied, True)
        except Exception:
            pass
        self.presenter = OverlayPresenter(self.ovr, self.handle, log=log, openvr=openvr)
        for _ in range(50):                      # wait (up to ~1 s) for a valid headset pose
            if self.update_pose():
                break
            time.sleep(0.02)
        # the session start, for head_pose_fields (yaw only, so it stays upright)
        fwd = -self.head_rot[:, 2]
        heading = math.atan2(-fwd[0], -fwd[2])
        c, s_ = math.cos(heading), math.sin(heading)
        self.start_rot = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
        self.start_pos = self.head_pos.copy()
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
        """(yaw, pitch) of a panel target from the head (degrees): the panel moves with the head, so this is fixed."""
        return None if target is None else self.geo.head_angles(*target)

    def head_pose_fields(self):
        """Head position (m, relative to the session start) and yaw/pitch/roll (deg), for information."""
        if not self.pose_valid:
            return {}
        r = self.start_rot.T @ self.head_rot          # head orientation relative to the start
        yaw = math.degrees(math.atan2(-r[0, 2], r[2, 2]))       # forward = -z column
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1, 2]))))
        roll = math.degrees(math.atan2(r[1, 0], r[1, 1]))
        d = self.start_rot.T @ (self.head_pos - self.start_pos)
        return {"head_yaw_deg": round(yaw, 3), "head_pitch_deg": round(pitch, 3),
                "head_roll_deg": round(roll, 3), "head_x_m": round(d[0], 4),
                "head_y_m": round(d[1], 4), "head_z_m": round(d[2], 4)}

    # ------------------------------------------------------------------ drawing
    def show(self, img):
        self.presenter.present(img)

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
            if getattr(self, "presenter", None) is not None:
                self.presenter.close()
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
