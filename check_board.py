import cv2, numpy as np
from pathlib import Path
import calibrate_cameras as c
cv2.ocl.setUseOpenCL(False)
folder = Path("calibration_images/14471490")
views, size = c.detect_folder(folder, (10, 7))
names = list(views); board = c.board_points((10, 7), 50.0)
obj = [board] * len(names); img = [views[n] for n in names]
flat = cv2.calibrateCameraExtended(obj, img, size, None, None, flags=cv2.CALIB_FIX_K3)
free = cv2.calibrateCameraROExtended(obj, img, size, 9, None, None, flags=cv2.CALIB_FIX_K3)
p = free[5].reshape(-1, 3)
A = np.c_[p[:, :2], np.ones(len(p))]
bend = p[:, 2] - A @ np.linalg.lstsq(A, p[:, 2], rcond=None)[0]
print(f"error, flat board assumed: {flat[0]:.3f} px")
print(f"error, board shape fitted: {free[0]:.3f} px")
print(f"board bend: {bend.max() - bend.min():.2f} mm")
for n, e in sorted(zip(names, flat[7].ravel()), key=lambda t: -t[1]):
    sharp = cv2.Laplacian(c.load_gray(folder / f"{n}.png"), cv2.CV_64F).var()
    print(f"{n}  error {e:.2f}  sharpness {sharp:.0f}")
