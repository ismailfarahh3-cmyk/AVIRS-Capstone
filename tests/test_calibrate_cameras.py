"""Hardware-free tests: a stand-in for PySpin and drawn checkerboards."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calibrate_cameras as cc  # noqa: E402

# Colour of each pixel in the repeating 2x2 tile, row by row, as BGR indices.
TILES = {"BayerRG": (2, 1, 1, 0), "BayerGR": (1, 2, 0, 1),
         "BayerGB": (1, 0, 2, 1), "BayerBG": (0, 1, 1, 2)}


def encode(bgr, pixel_format, padding=0):
    """Turn an 8-bit BGR image into the bytes a camera would send."""
    order, depth = pixel_format[:7], pixel_format[7:]
    height, width = bgr.shape[:2]
    mosaic = np.empty((height, width), np.uint16)
    for i, channel in enumerate(TILES[order]):
        mosaic[i // 2::2, i % 2::2] = bgr[i // 2::2, i % 2::2, channel]
    if depth == "8":
        rows = mosaic.astype(np.uint8)
    elif depth == "16":
        rows = (mosaic << 8 | 0x5A).astype("<u2").view(np.uint8)
    else:
        # Written bit by bit from the format definition, unlike the decoder.
        values = mosaic << 4 | 0xA
        bits = (values[:, :, None] >> np.arange(12)) & 1
        rows = np.packbits(bits.reshape(height, -1).astype(np.uint8), axis=1, bitorder="little")
    rows = np.pad(rows, ((0, 0), (0, padding)), constant_values=0xFF)
    return rows.ravel(), rows.shape[1]


# ----------------------------------------------------------- PySpin stand-in

class Entry:
    def __init__(self, name):
        self.name = name

    def GetSymbolic(self):
        return self.name

    GetValue = GetSymbolic


class Enum:
    """Offers the given options, or accepts anything when options is None."""

    def __init__(self, value="", options=None):
        self.value, self.options = value, options

    def GetEntryByName(self, name):
        return Entry(name) if self.options is None or name in self.options else None

    def GetCurrentEntry(self):
        return Entry(self.value)

    def SetIntValue(self, value):
        self.value = value


class Integer:
    def GetMax(self):
        return 2048

    def SetValue(self, value):
        pass


class Image:
    def __init__(self, bgr, pixel_format):
        self.shape = bgr.shape
        self.data, self.stride = encode(bgr, pixel_format)

    def IsIncomplete(self):
        return False

    def GetNDArray(self):
        raise FakeSpin.SpinnakerException("packed format")

    def GetData(self):
        return self.data

    def GetWidth(self):
        return self.shape[1]

    def GetHeight(self):
        return self.shape[0]

    def GetStride(self):
        return self.stride

    def Release(self):
        self.data[:] = 0  # the SDK reuses the memory


class Camera:
    def __init__(self, serial, current, options, frames=()):
        self.nodes = {"PixelFormat": Enum(current, options)}
        self.TLDevice = SimpleNamespace(DeviceSerialNumber=SimpleNamespace(GetValue=lambda: serial))
        self.frames = iter(frames)
        self.open = False

    def Init(self):
        self.open = True

    def DeInit(self):
        self.open = False

    def GetNodeMap(self):
        return self

    GetTLStreamNodeMap = GetNodeMap

    def GetNode(self, name):
        if name in ("OffsetX", "OffsetY", "Width", "Height"):
            return Integer()
        if name == "TriggerSoftware":
            return SimpleNamespace(Execute=lambda: None)
        return self.nodes.setdefault(name, Enum())

    def BeginAcquisition(self):
        pass

    EndAcquisition = BeginAcquisition

    def GetNextImage(self, timeout_ms):
        return Image(next(self.frames), self.nodes["PixelFormat"].value)


class FakeSpin:
    class SpinnakerException(Exception):
        pass

    CEnumerationPtr = CEnumEntryPtr = CIntegerPtr = CCommandPtr = staticmethod(lambda node: node)
    IsReadable = IsWritable = staticmethod(lambda node: node is not None)

    def __init__(self, cameras):
        self.cameras = cameras
        self.System = SimpleNamespace(GetInstance=lambda: self)
        self.released = False

    def GetCameras(self):
        return self

    def GetSize(self):
        return len(self.cameras)

    def GetByIndex(self, i):
        return self.cameras[i]

    def Clear(self):
        pass

    def ReleaseInstance(self):
        self.released = True


# -------------------------------------------------------------------- tests

@pytest.mark.parametrize("padding", [0, 16])
@pytest.mark.parametrize("pixel_format", cc.PIXEL_FORMATS)
def test_decode_keeps_colours_and_brightness(pixel_format, padding):
    scene = np.zeros((32, 48, 3), np.uint8)
    scene[:, :24], scene[:, 24:] = (30, 90, 200), (210, 120, 40)
    data, stride = encode(scene, pixel_format, padding)
    result = cc.bayer_to_bgr(data, 48, 32, stride, pixel_format)
    assert result.dtype == np.uint8 and result.shape == scene.shape
    # Colours mix at the edge between the two halves, so look beside it.
    np.testing.assert_array_equal(result[2:-2, 2:20], scene[2:-2, 2:20])
    np.testing.assert_array_equal(result[2:-2, 28:-2], scene[2:-2, 28:-2])


def test_12p_byte_layout():
    # Pixels 0xABC and 0x123 are sent as BC 3A 12; the top 8 bits are AB and 12.
    data = np.tile(np.array([0xBC, 0x3A, 0x12], np.uint8), 8 * 4)
    result = cc.bayer_to_bgr(data, 8, 8, 12, "BayerGB12p")
    assert set(np.unique(result[2:-2, 2:-2])) <= {0x12, (0xAB + 0x12) // 2, 0x5F, 0xAB}
    assert result.max() == 0xAB and result.min() == 0x12


def test_decode_rejects_wrong_size():
    with pytest.raises(RuntimeError, match="BayerGB12p.*unexpected size"):
        cc.bayer_to_bgr(np.zeros(64 * 64, np.uint8), 64, 64, 64, "BayerGB12p")


@pytest.mark.parametrize("current, options, expected", [
    ("BayerGB12p", ["BayerGB8", "BayerGB12p", "BayerGB16"], "BayerGB12p"),
    ("BayerGB8", ["BayerGB8", "BayerGB12p"], "BayerGB8"),
    ("Mono8", ["Mono8", "BayerGB8", "BayerGB12p"], "BayerGB12p"),
    ("BayerGB12Packed", ["BayerGB12Packed", "BayerGB8"], "BayerGB8"),
])
def test_format_choice(current, options, expected):
    cam = Camera("1", current, options)
    assert cc.SpinCamera(FakeSpin([cam]), cam, None, None).pixel_format == expected
    assert cam.nodes["PixelFormat"].value == expected


def test_missing_format_is_reported(monkeypatch):
    cam = Camera("14471490", "Mono8", ["Mono8", "RGB8"])
    spin = FakeSpin([cam])
    monkeypatch.setitem(sys.modules, "PySpin", spin)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    with pytest.raises(SystemExit, match="Camera 14471490: no usable pixel format.*set to Mono8"):
        cc.run_capture(SimpleNamespace(cameras=1, exposure_us=None, gain_db=None))
    assert spin.released and not cam.open


SIZE = 1024
K = np.array([[1100.0, 0, 515], [0, 1100, 508], [0, 0, 1]])
OFFSET = np.array([-120.0, 0, 0])  # second camera, in mm


def draw_board(rvec, tvec):
    """View of a board with 10x7 inner corners and 50 mm squares."""
    scale = 2  # pixels per mm on the flat drawing
    squares = np.indices((8, 11)).sum(axis=0) % 2 * 215 + 20
    flat = np.kron(squares, np.ones((50 * scale, 50 * scale))).astype(np.uint8)
    flat = cv2.copyMakeBorder(flat, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=235)
    offset = 50 + 80 / scale  # the first inner corner is the origin
    to_mm = np.array([[1 / scale, 0, 0.5 / scale - offset],
                      [0, 1 / scale, 0.5 / scale - offset], [0, 0, 1]])
    pose = np.column_stack([cv2.Rodrigues(rvec)[0][:, :2], tvec])
    gray = cv2.warpPerspective(flat, K @ pose @ to_mm, (SIZE, SIZE), flags=cv2.INTER_AREA,
                               borderValue=128)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_simulated_capture_then_calibrate(tmp_path, monkeypatch):
    """Drawn boards sent as BayerGB12p, saved by capture, then calibrated."""
    rng = np.random.default_rng(3)  # no two views alike, or capture rejects one
    left, right = [], []
    for _ in range(14):
        rvec = rng.uniform(-0.45, 0.45, 3)
        centre = np.array([rng.uniform(-80, 200), rng.uniform(-130, 130), rng.uniform(900, 1150)])
        tvec = centre - cv2.Rodrigues(rvec)[0] @ np.array([225.0, 150, 0])
        left.append(draw_board(rvec, tvec))
        right.append(draw_board(rvec, tvec + OFFSET))
    blank = [np.zeros_like(left[0])]
    formats = ["BayerGB8", "BayerGB12p", "BayerGB16"]
    spin = FakeSpin([Camera("111", "BayerGB12p", formats, left + blank),
                     Camera("222", "BayerGB12p", formats, right + blank)])
    monkeypatch.setitem(sys.modules, "PySpin", spin)
    keys = iter([ord(" ")] * len(left) + [ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    images, output = tmp_path / "images", tmp_path / "calibration.json"
    monkeypatch.setattr(sys, "argv", ["x", "capture", "--cameras", "2", "--images", str(images)])
    cc.main()
    assert len(list(images.glob("*/set_*.png"))) == 2 * len(left)
    monkeypatch.setattr(sys, "argv", ["x", "calibrate", "--images", str(images),
                                      "--output", str(output)])
    cc.main()

    result = json.loads(output.read_text())
    assert result["pattern_inner_corners"] == [10, 7]
    for cam in result["cameras"].values():
        assert cam["rms_px"] < 0.3
        np.testing.assert_allclose(cam["K"], K, atol=12)
    np.testing.assert_allclose(result["cameras"]["222"]["T_mm"], OFFSET, atol=3)


# ------------------------------------------------------------- photo checks

PATTERN = (10, 7)
CENTRE = np.array([0.0, 0, 1000])


def board_photo(rvec=(0, 0, 0), centre=CENTRE):
    rvec = np.array(rvec, float)
    return draw_board(rvec, centre - cv2.Rodrigues(rvec)[0] @ np.array([225.0, 150, 0]))


def problem_with(photo, max_blur=4.0):
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    corners = cc.find_corners(gray, PATTERN)
    assert corners is not None
    return cc.photo_problem(gray, corners, PATTERN, max_blur)[1]


def moving(photo, vertical):
    kernel = np.ones((9, 1) if vertical else (1, 9), np.float32) / 9
    return cv2.filter2D(photo, -1, kernel)


def test_photo_verdicts():
    photo = board_photo((0.2, 0.3, 0.1))
    assert problem_with(photo) is None
    assert "blurry" in problem_with(cv2.GaussianBlur(photo, (0, 0), 2.5))
    assert "blurry" in problem_with(moving(photo, vertical=False))
    assert "blurry" in problem_with(moving(photo, vertical=True))
    assert "too dark" in problem_with((photo * 0.1).astype(np.uint8))
    assert "too bright" in problem_with(cv2.convertScaleAbs(photo, alpha=1.3))
    glare = photo.copy()
    cv2.circle(glare, (560, 500), 90, (255, 255, 255), -1)
    gray = cv2.cvtColor(glare, cv2.COLOR_BGR2GRAY)
    # Glare that hides corners stops detection; either way it is not accepted.
    assert cc.find_corners(gray, PATTERN) is None or problem_with(glare)


def test_blur_ignores_brightness_and_noise():
    photo = cv2.GaussianBlur(board_photo(), (0, 0), 1.0)
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    corners = cc.find_corners(gray, PATTERN)
    noise = np.random.default_rng(0).normal(0, 4, gray.shape)
    dim = np.clip(gray * 0.5 + noise, 0, 255).astype(np.uint8)
    assert cc.edge_blur(dim, corners, PATTERN)[0] == pytest.approx(
        cc.edge_blur(gray, corners, PATTERN)[0], rel=0.25)


@pytest.mark.parametrize("rvec, side", [
    # Turning about the vertical (y) axis moves the right side, x > 0, by -sin.
    ((0, 0.5, 0), "right"), ((0, -0.5, 0), "left"),
    ((0.5, 0, 0), "top"), ((-0.5, 0, 0), "bottom"), ((0.1, 0.1, 0.3), None)])
def test_tilt_side(rvec, side):
    gray = cv2.cvtColor(board_photo(rvec), cv2.COLOR_BGR2GRAY)
    corners = cc.find_corners(gray, PATTERN)
    assert cc.tilt_side(cc.board_normal(corners, PATTERN, (SIZE, SIZE))) == side


def guided_poses():
    """Views that a person following the on-screen instructions would take."""
    poses = [((0.05, 0.05, 0), (x, y, 1100)) for x in (-235, 0, 235) for y in (-320, 0, 320)]
    for a in (0.45, 0.65):
        poses += [((a, 0, 0.1), (0, 0, 900)), ((-a, 0, 0.1), (0, 0, 900)),
                  ((0, a, -0.1), (0, 0, 900)), ((0, -a, -0.1), (0, 0, 900))]
    return poses


def project(rvec, centre, bend_mm=0.0):
    """Corners of a board that is bowed by bend_mm across its long side."""
    board = cc.board_points(PATTERN, 50.0).astype(float)
    board[:, 2] = bend_mm * (1 - ((board[:, 0] - 225) / 225) ** 2)
    rvec = np.array(rvec, float)
    tvec = np.array(centre, float) - cv2.Rodrigues(rvec)[0] @ np.array([225.0, 150, 0])
    points = cv2.projectPoints(board, rvec, tvec, K, None)[0]
    return points.astype(np.float32)


@pytest.mark.parametrize("bend_mm, complete", [(0.0, True), (5.0, False)])
def test_set_report(bend_mm, complete, capsys):
    rng = np.random.default_rng(2)
    photos = cc.PhotoSet(PATTERN, (SIZE, SIZE), 50.0)
    for i, (rvec, centre) in enumerate(guided_poses()):
        corners = project(rvec, centre, bend_mm)
        photos.add(str(i), (corners + rng.normal(0, 0.1, corners.shape)).astype(np.float32))
    lines, done = photos.report("1")
    text = "\n".join(lines)
    assert done == complete, text
    assert ("looks bent" in text) == (not complete), text


def test_missing_views_are_named():
    photos = cc.PhotoSet(PATTERN, (SIZE, SIZE), 50.0)
    photos.add("a", project((0, 0, 0), (-235, -320, 1100)))
    text = " | ".join(photos.missing())
    assert "bottom right" in text and "top left" not in text
    assert "left x2, right x2, top x2, bottom x2" in text and "14 more photos" in text
    assert photos.similar_to(project((0, 0, 0), (-230, -315, 1100))) == "a"
    assert photos.similar_to(project((0, 0.5, 0), (-235, -320, 1100))) is None


def test_capture_saves_only_good_photos(tmp_path, monkeypatch, capsys):
    good, other = board_photo(), board_photo((0.4, 0, 0))
    shots = [(np.zeros_like(good), " "), (cv2.GaussianBlur(good, (0, 0), 3), " "),
             (good, " "), (good, " "), (other, " "), (other, "u"), (good, "q")]
    monkeypatch.setitem(sys.modules, "PySpin",
                        FakeSpin([Camera("111", "BayerGB12p", ["BayerGB12p"],
                                         [frame for frame, _ in shots])]))
    keys = iter(ord(key) for _, key in shots)
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    images = tmp_path / "images"
    monkeypatch.setattr(sys, "argv", ["x", "capture", "--cameras", "1", "--pattern", "10x7",
                                      "--images", str(images)])
    cc.main()
    printed = capsys.readouterr().out
    assert [line.split(":")[1].split()[0] for line in printed.splitlines()
            if line.startswith("BAD")] == ["whole", "blurry", "almost"]
    assert "GOOD, saved set_0002" in printed and "Removed set_0002" in printed
    assert [p.name for p in images.glob("*/*.png")] == ["set_0001.png"]

    # The saved folder can be checked again without cameras, and is not changed.
    cv2.imwrite(str(images / "111" / "set_0009.png"), cv2.GaussianBlur(other, (0, 0), 3))
    monkeypatch.setattr(sys, "argv", ["x", "check", "--pattern", "10x7", "--images", str(images)])
    cc.main()
    printed = capsys.readouterr().out
    assert "GOOD  set_0001" in printed and "BAD   set_0009" in printed
    assert len(list(images.glob("*/*.png"))) == 2
