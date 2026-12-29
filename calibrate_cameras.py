"""Calibrate a rig of FLIR Grasshopper3 (GS3-U3-41C6C-C) cameras with a checkerboard.

Two steps:

  1. python calibrate_cameras.py capture
     Live preview of every connected camera. Move the board around and press
     SPACE to save one image per camera. Needs the Spinnaker SDK and PySpin.

  2. python calibrate_cameras.py calibrate
     Works from the saved images only (no cameras or PySpin needed). Writes
     calibration.json with, for each camera serial number:
       - K, dist           lens intrinsics and distortion (OpenCV convention)
       - R, T_mm           pose relative to the reference camera, so that
                           X_cam = R @ X_ref + T_mm
     Poses are only available for cameras that saw the board at the same
     moment as another camera in the rig.

Images are stored as <images>/<serial>/set_0001.png. Files with the same name
in different camera folders must have been taken at the same moment.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# OpenCV counts INNER corners, not squares. "10 x 7" could mean either, so by
# default both readings are tried: 10x7 inner corners, or 10x7 squares.
AUTO_PATTERNS = [(10, 7), (9, 6)]


# ---------------------------------------------------------------- detection

def canonical_order(gray, corners, pattern):
    """Give every physical corner the same index in every image.

    OpenCV may number the board starting from either end. That is harmless for
    a single camera but would corrupt the camera-to-camera poses, so the
    ordering is fixed using the square colours. This works when one pattern
    dimension is odd and the other even (true for 10x7 and 9x6).

    Returns None if any corner is not where dark and light squares alternate.
    OpenCV can report the grid shifted by one square, using the outer edge of
    the board as corners, when the board is partly outside the image.
    """
    cols, rows = pattern
    grid = corners.reshape(rows, cols, 2)

    # Corners must run clockwise in the image (x right, y down), never mirrored.
    along, down = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
    if along[0] * down[1] - along[1] * down[0] < 0:
        grid = grid[:, ::-1]

    # Sample the brightness of the four squares touching each corner.
    step_x, step_y = np.gradient(grid, axis=1) * 0.3, np.gradient(grid, axis=0) * 0.3
    smooth = cv2.blur(gray, (3, 3)).astype(np.float32)
    samples = []
    for sx, sy in ((-1, -1), (1, 1), (1, -1), (-1, 1)):
        x, y = np.moveaxis((grid + sx * step_x + sy * step_y).round().astype(int), -1, 0)
        if x.min() < 0 or y.min() < 0 or x.max() >= gray.shape[1] or y.max() >= gray.shape[0]:
            return None
        samples.append(smooth[y, x])
    a, b, c, d = samples
    # Positive where the squares up-left and down-right of the corner are dark.
    sign = np.where(np.indices((rows, cols)).sum(axis=0) % 2 == 0, 1, -1)
    if ((c + d - a - b) * sign).mean() < 0:
        grid, sign = grid[::-1, ::-1], -sign
    # Same test per corner, using the least favourable pair of squares.
    contrast = np.where(sign > 0, np.minimum(c, d) - np.maximum(a, b),
                        np.minimum(a, b) - np.maximum(c, d))
    if contrast.min() < 0.25 * np.median(contrast) or np.median(contrast) <= 0:
        return None
    return grid.reshape(-1, 1, 2).astype(np.float32)


def find_corners(gray, pattern, width=1024):
    """Accurate sub-pixel detection, or None if the whole board isn't visible.

    The board is located on a shrunken image (about 10x faster on 4 MP images)
    and each corner is then refined at full resolution.
    """
    scale = min(1.0, width / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    found, corners = cv2.findChessboardCornersSB(small, pattern, flags=flags)
    if not found:
        return None
    corners = ((corners + 0.5) / scale - 0.5).astype(np.float32)

    # Keep the refinement window well inside the squares next to each corner.
    grid = corners.reshape(pattern[1], pattern[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=axis), axis=2).min() for axis in (0, 1))
    half_window = int(np.clip(spacing / 4, 2, 11))
    corners = cv2.cornerSubPix(gray, corners, (half_window, half_window), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-3))
    return canonical_order(gray, corners, pattern)


def find_corners_fast(gray, pattern, width=640):
    """Rough detection on a shrunken image, for the live preview."""
    scale = width / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)
    found, corners = cv2.findChessboardCorners(small, pattern, flags=flags)
    return corners / scale if found else None


def parse_pattern(text):
    if text == "auto":
        return None
    try:
        cols, rows = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("use COLSxROWS inner corners, e.g. 10x7, or 'auto'")
    if min(cols, rows) < 3:
        raise argparse.ArgumentTypeError("need at least 3x3 inner corners")
    if (cols + rows) % 2 == 0:
        raise argparse.ArgumentTypeError(
            "one dimension must be odd and the other even, otherwise the board "
            "looks the same upside down")
    return cols, rows


# ------------------------------------------------------------------ capture

BAYER_CODES = {
    "BayerRG": cv2.COLOR_BayerRGGB2BGR,
    "BayerGR": cv2.COLOR_BayerGRBG2BGR,
    "BayerGB": cv2.COLOR_BayerGBRG2BGR,
    "BayerBG": cv2.COLOR_BayerBGGR2BGR,
}
# Supported bit depths, in the order they are tried. 12p comes first because it
# is the format all four cameras were seen streaming in SpinView.
BAYER_DEPTHS = {"12p": 12, "8": 8, "16": 16}
PIXEL_FORMATS = [order + depth for depth in BAYER_DEPTHS for order in BAYER_CODES]


def bayer_to_bgr(data, width, height, stride, pixel_format):
    """Convert one raw camera buffer to an 8-bit BGR image.

    The format name gives both the colour order and the bit depth, for example
    BayerGB12p. Deeper formats keep their 8 most significant bits, which is all
    the corner detection uses.
    """
    order, depth = pixel_format[:7], pixel_format[7:]
    row_bytes = width * BAYER_DEPTHS[depth] // 8
    raw = np.frombuffer(data, np.uint8)
    if stride < row_bytes or raw.size < stride * height:
        raise RuntimeError(f"{pixel_format} image of {width}x{height} has an unexpected size: "
                           f"{raw.size} bytes, {stride} per row")
    rows = raw[:stride * height].reshape(height, stride)[:, :row_bytes]
    if depth == "12p":
        # Two pixels in three bytes, low bits first: the middle byte holds the
        # top of the first pixel (low half) and the bottom of the second.
        pixels = np.empty((height, width), np.uint8)
        pixels[:, 0::2] = (rows[:, 1::3] << 4) | (rows[:, 0::3] >> 4)
        pixels[:, 1::2] = rows[:, 2::3]
    elif depth == "16":
        pixels = rows[:, 1::2].copy()  # little endian, data in the top bits
    else:
        pixels = rows.copy()
    return cv2.cvtColor(pixels, BAYER_CODES[order])


class SpinCamera:
    """One camera, software triggered, delivering full resolution BGR images."""

    def __init__(self, pyspin, cam, exposure_us, gain_db):
        self.ps, self.cam = pyspin, cam
        cam.Init()
        try:
            self.nodes = cam.GetNodeMap()
            self.serial = cam.TLDevice.DeviceSerialNumber.GetValue()
            self._configure(exposure_us, gain_db)
            cam.BeginAcquisition()
        except BaseException:
            cam.DeInit()
            raise

    def _set_enum(self, name, value):
        node = self.ps.CEnumerationPtr(self.nodes.GetNode(name))
        if not self.ps.IsWritable(node):
            raise RuntimeError(f"camera setting {name} is not writable")
        entry = self.ps.CEnumEntryPtr(node.GetEntryByName(value))
        if not self.ps.IsReadable(entry):
            raise RuntimeError(f"camera setting {name} has no option {value}")
        node.SetIntValue(entry.GetValue())

    def _set_float(self, name, value):
        node = self.ps.CFloatPtr(self.nodes.GetNode(name))
        if not self.ps.IsWritable(node):
            raise RuntimeError(f"camera setting {name} is not writable")
        low, high = node.GetMin(), node.GetMax()
        if not low <= value <= high:
            raise RuntimeError(f"{name}={value} is outside {low:.1f} to {high:.1f}")
        node.SetValue(value)

    def _choose_pixel_format(self):
        """Keep the camera's current format if supported, else pick one it offers."""
        node = self.ps.CEnumerationPtr(self.nodes.GetNode("PixelFormat"))
        if not self.ps.IsReadable(node):
            raise RuntimeError("camera setting PixelFormat is not readable")
        current = node.GetCurrentEntry().GetSymbolic()
        if current in PIXEL_FORMATS:
            return current
        for name in PIXEL_FORMATS:
            if self.ps.IsReadable(self.ps.CEnumEntryPtr(node.GetEntryByName(name))):
                return name
        raise RuntimeError(
            f"no usable pixel format. The camera is set to {current} and offers none of "
            f"{', '.join(PIXEL_FORMATS)}. Check the PixelFormat list in SpinView.")

    def _full_frame(self):
        # The calibration is only valid for the image region it was made with.
        for name in ("OffsetX", "OffsetY", "Width", "Height"):
            node = self.ps.CIntegerPtr(self.nodes.GetNode(name))
            if self.ps.IsWritable(node):
                node.SetValue(0 if name.startswith("Offset") else node.GetMax())

    def _configure(self, exposure_us, gain_db):
        self._set_enum("TriggerMode", "Off")
        self._full_frame()
        self.pixel_format = self._choose_pixel_format()
        self._set_enum("PixelFormat", self.pixel_format)

        if exposure_us is None:
            self._set_enum("ExposureAuto", "Continuous")
        else:
            self._set_enum("ExposureAuto", "Off")
            self._set_float("ExposureTime", exposure_us)
        if gain_db is None:
            self._set_enum("GainAuto", "Continuous")
        else:
            self._set_enum("GainAuto", "Off")
            self._set_float("Gain", gain_db)

        self._set_enum("AcquisitionMode", "Continuous")
        stream = self.cam.GetTLStreamNodeMap()
        mode = self.ps.CEnumerationPtr(stream.GetNode("StreamBufferHandlingMode"))
        mode.SetIntValue(mode.GetEntryByName("NewestOnly").GetValue())

        # Triggering keeps four 4 MP cameras from flooding the USB bus and makes
        # them expose together (within a few ms, so hold the board still).
        self._set_enum("TriggerSelector", "FrameStart")
        self._set_enum("TriggerSource", "Software")
        self._set_enum("TriggerMode", "On")

    def trigger(self):
        self.ps.CCommandPtr(self.nodes.GetNode("TriggerSoftware")).Execute()

    def read(self, timeout_ms=2000):
        """Return the triggered image, or None if it was lost or damaged."""
        try:
            image = self.cam.GetNextImage(timeout_ms)
        except self.ps.SpinnakerException:
            return None
        try:
            if image.IsIncomplete():
                return None
            # GetNDArray() refuses packed formats such as BayerGB12p.
            return bayer_to_bgr(image.GetData(), image.GetWidth(), image.GetHeight(),
                                image.GetStride(), self.pixel_format)
        finally:
            image.Release()

    def close(self):
        try:
            self.cam.EndAcquisition()
            self._set_enum("TriggerMode", "Off")
        finally:
            self.cam.DeInit()


def next_set_number(root):
    numbers = [int(p.stem[4:]) for p in root.glob("*/set_*.png") if p.stem[4:].isdigit()]
    return max(numbers, default=0) + 1


def draw_tile(serial, image, corners, history, count, size=640):
    """Preview tile: past corners in orange, the current board in green."""
    scale = size / image.shape[1]
    tile = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for past in history:
        for x, y in past.reshape(-1, 2) * scale:
            cv2.circle(tile, (int(x), int(y)), 2, (0, 140, 255), -1)
    if corners is not None:
        for x, y in corners.reshape(-1, 2) * scale:
            cv2.circle(tile, (int(x), int(y)), 4, (0, 255, 0), 1)
    colour = (0, 255, 0) if corners is not None else (0, 0, 255)
    cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), colour, 3)
    cv2.putText(tile, f"{serial}  saved: {count}", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return tile


def tile_grid(tiles):
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
             for t in tiles]
    if len(tiles) == 1:
        return tiles[0]
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    half = 2 if len(tiles) <= 4 else (len(tiles) + 1) // 2
    return np.vstack([np.hstack(tiles[i:i + half]) for i in range(0, len(tiles), half)])


def run_capture(args):
    try:
        import PySpin
    except ImportError:
        sys.exit("PySpin is not installed in this Python. Install the Spinnaker SDK, then the "
                 "PySpin wheel that matches both the SDK version and your Python version.")

    system = PySpin.System.GetInstance()
    found = system.GetCameras()
    cameras = []
    try:
        if found.GetSize() != args.cameras:
            sys.exit(f"Found {found.GetSize()} camera(s), expected {args.cameras}. Check the USB "
                     "cables and close SpinView, or pass --cameras N.")
        for i in range(found.GetSize()):
            problem = None
            try:
                cameras.append(SpinCamera(PySpin, found.GetByIndex(i), args.exposure_us,
                                          args.gain_db))
            except (RuntimeError, PySpin.SpinnakerException) as error:
                problem = str(error)
            if problem:
                # Exit only after the exception is gone: its traceback refers to the
                # camera, and the clean-up below would fail and hide the message.
                serial = found.GetByIndex(i).TLDevice.DeviceSerialNumber.GetValue()
                sys.exit(f"Camera {serial}: {problem}")
        cameras.sort(key=lambda c: c.serial)
        print("Cameras:", ", ".join(f"{c.serial} ({c.pixel_format})" for c in cameras))
        capture_loop(cameras, args)
    finally:
        # Spinnaker insists that every camera reference is gone before release.
        for camera in cameras:
            try:
                camera.close()
            except PySpin.SpinnakerException as error:
                print(f"Warning: could not close {camera.serial}: {error}")
            camera.nodes = camera.cam = None
        cameras.clear()
        found.Clear()
        system.ReleaseInstance()
        cv2.destroyAllWindows()


def capture_loop(cameras, args):
    number = next_set_number(args.images)
    history = {c.serial: [] for c in cameras}
    pattern = args.pattern
    window = "Calibration capture - SPACE: save, Q: quit"
    print("SPACE saves a set, Q quits. Green border = board seen by that camera.")

    with ThreadPoolExecutor(len(cameras)) as pool:
        while True:
            for camera in cameras:
                camera.trigger()
            frames = list(pool.map(lambda c: c.read(), cameras))
            for camera, frame in zip(cameras, frames):
                if frame is None:
                    print(f"{camera.serial}: frame lost")

            grays = [None if f is None else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
            for candidate in [pattern] if pattern else AUTO_PATTERNS:
                boards = list(pool.map(
                    lambda g: None if g is None else find_corners_fast(g, candidate), grays))
                if any(b is not None for b in boards):
                    break

            tiles = [draw_tile(c.serial, np.zeros((2048, 2048, 3), np.uint8) if f is None else f,
                               b, history[c.serial], len(history[c.serial]))
                     for c, f, b in zip(cameras, frames, boards)]
            view = tile_grid(tiles)
            shrink = min(1.0, args.window_height / view.shape[0])
            cv2.imshow(window, cv2.resize(view, None, fx=shrink, fy=shrink,
                                          interpolation=cv2.INTER_AREA))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return
            if key != ord(" "):
                continue
            if any(f is None for f in frames):
                print("Not saved: a camera lost its frame, try again.")
                continue
            if all(b is None for b in boards):
                print("Not saved: no camera sees the whole board.")
                continue
            for camera, frame, board in zip(cameras, frames, boards):
                folder = args.images / camera.serial
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"set_{number:04d}.png"
                if not cv2.imwrite(str(path), frame):
                    raise RuntimeError(f"could not write {path}")
                if board is not None:
                    history[camera.serial].append(board)
            seen = [c.serial for c, b in zip(cameras, boards) if b is not None]
            print(f"Saved set {number}; board seen by {', '.join(seen)}")
            number += 1


# ---------------------------------------------------------------- calibrate

def board_points(pattern, square_mm):
    cols, rows = pattern
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return points


def load_gray(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"could not read {path}")
    return gray


def choose_pattern(folders):
    """Work out which reading of '10 x 7' matches the printed board.

    The larger pattern is tried first because the smaller one also fits inside
    a larger board.
    """
    images = [p for f in folders for p in sorted(f.glob("*.png"))]
    images = images[::max(1, len(images) // 40)]
    for pattern in AUTO_PATTERNS:
        with ThreadPoolExecutor(4) as pool:
            hits = sum(pool.map(lambda p: find_corners(load_gray(p), pattern) is not None, images))
        if hits >= 2:
            print(f"Board has {pattern[0]}x{pattern[1]} inner corners "
                  f"(found in {hits} of {len(images)} sampled images)")
            return pattern
    sys.exit("No checkerboard found. Check that the whole board is visible and in focus, "
             "or give the inner corner count with --pattern.")


def detect_folder(folder, pattern):
    """Return ({image name: corners}, (width, height)) for one camera."""
    paths = sorted(folder.glob("*.png"))

    def work(path):
        gray = load_gray(path)
        return path.stem, find_corners(gray, pattern), gray.shape[::-1]

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(work, paths))
    sizes = {size for _, _, size in results}
    if len(sizes) != 1:
        raise RuntimeError(f"{folder} mixes image sizes: {sorted(sizes)}")
    return {name: c for name, c, _ in results if c is not None}, sizes.pop()


def coverage(views, size, cells=8):
    """Fraction of an 8x8 grid over the image containing at least one corner."""
    points = np.concatenate([v.reshape(-1, 2) for v in views.values()])
    index = np.clip((points / size * cells).astype(int), 0, cells - 1)
    return len({tuple(i) for i in index}) / cells ** 2


def calibrate_intrinsics(views, size, board, min_views, use_k3):
    """Calibrate one camera, dropping views that fit much worse than the rest."""
    views = dict(views)
    flags = 0 if use_k3 else cv2.CALIB_FIX_K3
    dropped = []
    while True:
        names = list(views)
        rms, K, dist, _, _, std, _, errors = cv2.calibrateCameraExtended(
            [board] * len(names), [views[n] for n in names], size, None, None, flags=flags)
        errors = errors.ravel()
        worst = int(errors.argmax())
        limit = max(0.5, 3 * float(np.median(errors)))
        if errors[worst] <= limit or len(names) <= min_views:
            break
        dropped.append(names[worst])
        del views[names[worst]]
    return {"rms": float(rms), "K": K, "dist": dist.ravel()[:5],
            "std": std.ravel()[:4], "views": views, "dropped": dropped}


def calibrate_pair(a, b, board, size):
    """Pose of camera b relative to camera a, from the images both used.

    Every shared image gives its own estimate of the relative pose. Images that
    disagree with the rest (the board moved between exposures) are dropped.
    """
    def board_pose(cam, name):
        _, rvec, tvec = cv2.solvePnP(board, cam["views"][name], cam["K"], cam["dist"])
        return cv2.Rodrigues(rvec)[0], tvec

    names = sorted(a["views"].keys() & b["views"].keys())
    estimates = []
    for name in names:
        (Ra, Ta), (Rb, Tb) = board_pose(a, name), board_pose(b, name)
        R = Rb @ Ra.T
        estimates.append((R, Tb - R @ Ta))
    rotations = np.array([R for R, _ in estimates])
    traces = np.einsum("aij,bij->ab", rotations, rotations)
    angles = np.degrees(np.arccos(np.clip((traces - 1) / 2, -1, 1)))
    centre = int(np.median(angles, axis=1).argmin())
    shifts = np.array([np.linalg.norm(T - estimates[centre][1]) for _, T in estimates])
    keep = ((angles[centre] <= max(1.0, 5 * np.median(angles[centre])))
            & (shifts <= max(10.0, 5 * np.median(shifts))))
    used = [n for n, k in zip(names, keep) if k]
    dropped = [n for n, k in zip(names, keep) if not k]

    R, T = estimates[centre]
    result = cv2.stereoCalibrateExtended(
        [board] * len(used), [a["views"][n] for n in used], [b["views"][n] for n in used],
        a["K"].copy(), a["dist"].copy(), b["K"].copy(), b["dist"].copy(), size,
        R.copy(), T.copy(),
        flags=cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_USE_EXTRINSIC_GUESS,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-8))
    return {"rms": float(result[0]), "R": result[5], "T": result[6],
            "shared": len(used), "dropped": dropped}


def calibrate_poses(cams, reference, board, min_shared):
    """Chain cameras to the reference through the pairs with most shared views."""
    poses = {reference: {"R": np.eye(3), "T": np.zeros((3, 1)), "via": None,
                         "rms": 0.0, "shared": 0, "dropped": []}}
    while len(poses) < len(cams):
        links = [(len(cams[a]["views"].keys() & cams[b]["views"].keys()), a, b)
                 for a in poses for b in cams if b not in poses]
        shared, a, b = max(links)
        if shared < min_shared:
            break
        pair = calibrate_pair(cams[a], cams[b], board, cams[a]["size"])
        poses[b] = {**pair, "via": a, "R": pair["R"] @ poses[a]["R"],
                    "T": pair["R"] @ poses[a]["T"] + pair["T"]}
    return poses


def run_calibrate(args):
    if not args.images.is_dir():
        sys.exit(f"{args.images} does not exist. Run the capture step first.")
    folders = sorted(f for f in args.images.iterdir() if f.is_dir() and any(f.glob("*.png")))
    if not folders:
        sys.exit(f"No images found in {args.images}/<serial>/*.png")

    pattern = args.pattern or choose_pattern(folders)
    board = board_points(pattern, args.square_mm)

    cams, failed, warnings = {}, [], []
    for folder in folders:
        serial = folder.name
        views, size = detect_folder(folder, pattern)
        total = len(list(folder.glob("*.png")))
        print(f"\n{serial}: board found in {len(views)} of {total} images")
        if len(views) < args.min_views:
            failed.append(serial)
            print(f"  SKIPPED: need at least {args.min_views} images with the whole board visible")
            continue
        cam = calibrate_intrinsics(views, size, board, args.min_views, args.k3)
        cam["size"], cam["coverage"] = size, coverage(cam["views"], size)
        cams[serial] = cam
        K, std = cam["K"], cam["std"]
        print(f"  reprojection error {cam['rms']:.3f} px, {len(cam['views'])} images used")
        print(f"  fx {K[0, 0]:.1f} +/- {std[0]:.1f}   fy {K[1, 1]:.1f} +/- {std[1]:.1f}   "
              f"cx {K[0, 2]:.1f} +/- {std[2]:.1f}   cy {K[1, 2]:.1f} +/- {std[3]:.1f}")
        print(f"  distortion {np.array2string(cam['dist'], precision=4, suppress_small=True)}")
        if cam["dropped"]:
            print(f"  dropped as outliers: {', '.join(cam['dropped'])}")
        if cam["rms"] > 0.5:
            warnings.append(f"{serial}: error above 0.5 px. Look for blur, a bent board or motion.")
        if cam["coverage"] < 0.6:
            warnings.append(f"{serial}: corners cover only {cam['coverage']:.0%} of the image. Add "
                            "images with the board near the edges and corners.")
        if std[0] > 0.005 * K[0, 0]:
            warnings.append(f"{serial}: focal length is uncertain. Add images with the board "
                            "tilted 30-45 degrees.")
    if not cams:
        sys.exit("\nNo camera could be calibrated.")

    reference = args.reference or next(iter(cams))
    if reference not in cams:
        sys.exit(f"\nReference camera {reference} was not calibrated. Available: {', '.join(cams)}")
    poses = calibrate_poses(cams, reference, board, args.min_shared)

    print(f"\nPoses relative to {reference}:")
    for serial in cams:
        if serial == reference:
            continue
        if serial not in poses:
            print(f"  {serial}: none")
            warnings.append(f"{serial}: no pose. It needs {args.min_shared}+ sets where it and "
                            "another connected camera both see the whole board.")
            continue
        p = poses[serial]
        angle = np.degrees(np.linalg.norm(cv2.Rodrigues(p["R"])[0]))
        print(f"  {serial}: distance {np.linalg.norm(p['T']):.1f} mm, rotated {angle:.2f} deg "
              f"(error {p['rms']:.3f} px, {p['shared']} sets shared with {p['via']})")
        if p["dropped"]:
            print(f"    dropped, cameras disagree: {', '.join(p['dropped'])}")
        if p["shared"] < args.min_shared or len(p["dropped"]) > p["shared"]:
            warnings.append(f"{serial}: pose is unreliable, too few sets agree with each other. "
                            "Hold the board still while saving.")
        if p["rms"] > 1.0:
            warnings.append(f"{serial}: pose error above 1 px. The board probably moved during "
                            "capture, or a camera was bumped.")

    output = {"pattern_inner_corners": pattern, "square_mm": args.square_mm,
              "reference_camera": reference,
              "pose_convention": "X_cam = R @ X_ref + T_mm", "cameras": {}}
    for serial, cam in cams.items():
        pose = poses.get(serial)
        output["cameras"][serial] = {
            "image_size": cam["size"], "K": cam["K"].tolist(), "dist": cam["dist"].tolist(),
            "rms_px": cam["rms"], "images_used": len(cam["views"]),
            "R": pose["R"].tolist() if pose else None,
            "T_mm": pose["T"].ravel().tolist() if pose else None,
            "pose_rms_px": pose["rms"] if pose else None}
    args.output.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {args.output}")
    for warning in warnings:
        print("WARNING:", warning)
    if failed:
        sys.exit(f"Not calibrated: {', '.join(failed)}")


# --------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--images", type=Path, default=Path("calibration_images"))
    common.add_argument("--pattern", type=parse_pattern, default=None, metavar="COLSxROWS",
                        help="INNER corners, e.g. 10x7 (default: auto, tries 10x7 then 9x6)")

    capture = commands.add_parser("capture", parents=[common], help="take images")
    capture.add_argument("--cameras", type=int, default=4, help="cameras expected (default 4)")
    capture.add_argument("--exposure-us", type=float, help="fixed exposure (default: auto)")
    capture.add_argument("--gain-db", type=float, help="fixed gain (default: auto)")
    capture.add_argument("--window-height", type=int, default=900, help="preview height in pixels")

    calibrate = commands.add_parser("calibrate", parents=[common], help="compute calibration")
    calibrate.add_argument("--square-mm", type=float, default=50.0, help="default 50")
    calibrate.add_argument("--output", type=Path, default=Path("calibration.json"))
    calibrate.add_argument("--reference", help="serial of the origin camera (default: first)")
    calibrate.add_argument("--min-views", type=int, default=10, help="images needed per camera")
    calibrate.add_argument("--min-shared", type=int, default=5, help="shared sets needed per pose")
    calibrate.add_argument("--k3", action="store_true",
                           help="also fit the k3 distortion term (wide-angle lenses)")

    args = parser.parse_args()
    cv2.ocl.setUseOpenCL(False)  # not reliable when detecting from several threads
    run_capture(args) if args.command == "capture" else run_calibrate(args)


if __name__ == "__main__":
    main()
