# AVIRS Capstone

**AVIRS** stands for **Advanced Vision Integration for Road Safety**.

This student capstone project is building a modular data capture framework for the VISION/AVIRS multisensor research platform. It will record data from several types of sensor in one session, and let researchers add, replace or remove sensors without redesigning the software.

## Goals

- **Reliable capture:** set up, start, monitor and stop a recording session the same way every time, with or without a user interface open.
- **Modular sensors:** each sensor type plugs into the core through a common, documented interface.
- **Trustworthy data:** save original sensor values with timestamps and metadata, check them for completeness, and support replay.
- **Measured timing:** compare synchronization methods and record offsets, drift and dropped data.
- **Lossless image storage:** study ways to compress raw Bayer camera frames while keeping every pixel value exact.

The project will also compare using one capture computer with using several. Live previews are planned as a diagnostic aid, not the core of the system.

## Sensors

| Stage | Sensors |
|---|---|
| Initial | 4 × FLIR Grasshopper3 RGB cameras (GS3-U3-41C6C-C), 1 × 16-channel LiDAR |
| Planned | FLIR ADK thermal cameras; radar: 4 × SMS-DRVEGRD-169, 1 × smartmicro DRVEGRD 152, 1 × Continental ARS 548 RDI |
| Possible later | More RGB cameras and LiDAR units, GNSS/GPS, IMUs, temperature sensors |

## Current status

The project is at an early stage, and the capture framework has not been built yet. The repository currently contains one tool, [calibrate_cameras.py](calibrate_cameras.py), which calibrates the RGB cameras with a checkerboard. Its calibration step has been tested on simulated images; it has not yet been run with the real cameras.

## Camera calibration

Create an environment and install the dependencies (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Taking images also requires the Spinnaker SDK and a PySpin wheel that matches both the SDK and your Python version. Calibrating from saved images does not.

```powershell
.venv\Scripts\python calibrate_cameras.py capture     # SPACE takes a photo, U undoes it, Q quits
.venv\Scripts\python calibrate_cameras.py check       # optional: checks photos already saved
.venv\Scripts\python calibrate_cameras.py calibrate   # writes calibration.json
```

Capture checks every photo as it is taken. It saves the photo only if the whole board is visible, sharp and well lit, and the view differs from the ones already saved. After each photo it lists the views still needed. From the 8th photo it also shows the calibration error so far and warns if the board looks bent. The set is ready when it prints `SET COMPLETE`.

If good photos are rejected as blurry, compare the live blur number with a photo you trust and set the limit with `--max-blur` (default 4 px). Start a new set, by renaming `calibration_images`, whenever the board, focus or aperture changes.

Capture keeps the pixel format each camera is set to when it is 8-bit, 12-bit packed (`12p`) or 16-bit Bayer, such as `BayerGB12p`. Otherwise it picks one of those that the camera offers. Images are saved as 8-bit PNG.

Add `--help` after either command to see its options.

The tests need no cameras. They use a stand-in for PySpin and drawn checkerboards:

```powershell
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest
```
