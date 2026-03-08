import dv_processing as dv
import numpy as np
import cv2
from datetime import timedelta
from collections import defaultdict

# =========================
# Camera
# =========================
capture = dv.io.camera.open()
if capture is None:
    raise RuntimeError("No event camera found")
if not capture.isEventStreamAvailable():
    raise RuntimeError("Camera has no event stream")

width, height = capture.getEventResolution()
print("Camera resolution:", (width, height))

# =========================
# Parameters
# =========================
SLICE_US = 15000
TARGET_RATE = 150000
MIN_EVENTS = 300

ROI_W = 200
ROI_H = 200

BLOCK = 24
MIN_POINTS_PER_BLOCK = 6
MAX_POINTS_PER_BLOCK = 30
MAX_COND = 1e6
MAX_FLOW_PX_PER_US = 10000.0

DEBUG_PRINT = True

# 只保留绝对值最大的前多少比例 block
TOP_RATIO = 0.3

# 最低速度阈值（单位：px/us）
MIN_ABS_VX = 0.001

# =========================
# Center ROI
# =========================
roi_x0 = width // 2 - ROI_W // 2
roi_y0 = height // 2 - ROI_H // 2
roi_x1 = roi_x0 + ROI_W
roi_y1 = roi_y0 + ROI_H

slicer = dv.EventStreamSlicer()


import dv_processing as dv
import numpy as np
import cv2
from datetime import timedelta
from collections import defaultdict

# =========================
# Camera
# =========================
capture = dv.io.camera.open()
if capture is None:
    raise RuntimeError("No event camera found")
if not capture.isEventStreamAvailable():
    raise RuntimeError("Camera has no event stream")

width, height = capture.getEventResolution()
print("Camera resolution:", (width, height))

# =========================
# Parameters
# =========================
SLICE_US = 15000
TARGET_RATE = 150000
MIN_EVENTS = 300

ROI_W = 160
ROI_H = 160

BLOCK = 24
MIN_POINTS_PER_BLOCK = 6
MAX_POINTS_PER_BLOCK = 30
MAX_COND = 1e6
MAX_FLOW_PX_PER_US = 10000.0

DEBUG_PRINT = True

# 只保留绝对值最大的前多少比例 block
TOP_RATIO = 0.3

# 最低速度阈值（单位：px/us）
MIN_ABS_VX = 0.001

# =========================
# Center ROI
# =========================
roi_x0 = width // 2 - ROI_W // 2
roi_y0 = height // 2 - ROI_H // 2
roi_x1 = roi_x0 + ROI_W
roi_y1 = roi_y0 + ROI_H

slicer = dv.EventStreamSlicer()


def fit_horizontal_flow(points):
    """
    Fit t = a*x + c
    Return vx = 1/a   (unit: px/us)
    """
    if len(points) < MIN_POINTS_PER_BLOCK:
        return None

    pts = np.asarray(points, dtype=np.float64)
    x = pts[:, 0]
    t = pts[:, 2]

    if np.std(x) < 1.0:
        return None

    A = np.stack([x, np.ones_like(x)], axis=1)

    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > MAX_COND:
        return None

    try:
        params, _, _, _ = np.linalg.lstsq(A, t, rcond=None)
    except np.linalg.LinAlgError:
        return None

    a, _ = params
    if abs(a) < 1e-9:
        return None

    vx = 1.0 / a

    if not np.isfinite(vx):
        return None
    if abs(vx) > MAX_FLOW_PX_PER_US:
        return None

    return vx


def robust_top_stat(values):
    """
    Keep strongest |vx| blocks, then take median.
    """
    if len(values) == 0:
        return None, 0, 0

    arr = np.asarray(values, dtype=np.float64)

    # 先去掉太小的
    arr = arr[np.abs(arr) >= MIN_ABS_VX]
    if len(arr) == 0:
        return None, 0, 0

    # 按绝对值排序，取 top_ratio
    idx = np.argsort(np.abs(arr))[::-1]
    k = max(1, int(len(arr) * TOP_RATIO))
    strong = arr[idx[:k]]

    med = float(np.median(strong))
    return med, len(arr), len(strong)


def process_slice(events: dv.EventStore):
    try:
        events = events.sliceRate(TARGET_RATE)
    except Exception:
        pass

    frame = np.zeros((height, width), dtype=np.uint8)

    # key = (bx, by, polarity)
    cells = defaultdict(list)
    count_roi = 0

    for e in events:
        x = int(e.x())
        y = int(e.y())
        t = float(e.timestamp())   # us
        p = bool(e.polarity())

        frame[y, x] = 255

        if not (roi_x0 <= x < roi_x1 and roi_y0 <= y < roi_y1):
            continue

        count_roi += 1

        xr = x - roi_x0
        yr = y - roi_y0

        bx = xr // BLOCK
        by = yr // BLOCK

        key = (bx, by, p)
        if len(cells[key]) < MAX_POINTS_PER_BLOCK:
            cells[key].append((xr, yr, t))

    vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (roi_x0, roi_y0), (roi_x1, roi_y1), (255, 0, 0), 1)

    if count_roi < MIN_EVENTS:
        cv2.putText(
            vis,
            f"ROI events: {count_roi} < {MIN_EVENTS}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("ROI median vx", vis)
        return

    vx_values = []

    total_blocks = len(cells)
    fit_ok_blocks = 0

    for _, pts in cells.items():
        vx = fit_horizontal_flow(pts)
        if vx is None:
            continue
        fit_ok_blocks += 1
        vx_values.append(vx)

    median_vx, used_blocks, strong_blocks = robust_top_stat(vx_values)

    if DEBUG_PRINT:
        print(
            f"ROI events={count_roi}, total_blocks={total_blocks}, "
            f"fit_ok={fit_ok_blocks}, used={used_blocks}, strong={strong_blocks}, "
            f"median_vx(px/us)={median_vx}"
        )

    if median_vx is None:
        text = "median_vx: None"
        color = (0, 0, 255)
        median_vx_px_s = None
    else:
        median_vx_px_s = median_vx * 1e6  # px/s
        text = f"median_vx: {median_vx_px_s:.1f} px/s"
        if median_vx > 0:
            color = (0, 255, 0)
        elif median_vx < 0:
            color = (0, 255, 255)
        else:
            color = (255, 255, 255)

    cv2.putText(
        vis,
        text,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        vis,
        f"ROI events: {count_roi}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        vis,
        f"fit_ok: {fit_ok_blocks}, used: {used_blocks}, strong: {strong_blocks}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # 只画一根中心水平箭头
    cx = (roi_x0 + roi_x1) // 2
    cy = (roi_y0 + roi_y1) // 2

    if median_vx is not None:
        arrow_scale = 0.0005  # 由于现在显示 px/s，所以箭头缩放单独设
        dx = median_vx_px_s * arrow_scale
        x2 = int(cx + dx)
        x2 = max(0, min(width - 1, x2))
        cv2.arrowedLine(vis, (cx, cy), (x2, cy), (0, 255, 0), 2, tipLength=0.25)

    cv2.imshow("ROI median vx", vis)


slicer.doEveryTimeInterval(timedelta(microseconds=SLICE_US), process_slice)

while capture.isRunning():
    batch = capture.getNextEventBatch()
    if batch is not None:
        slicer.accept(batch)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()


def robust_top_stat(values):
    """
    Keep strongest |vx| blocks, then take median.
    """
    if len(values) == 0:
        return None, 0, 0

    arr = np.asarray(values, dtype=np.float64)

    # 先去掉太小的
    arr = arr[np.abs(arr) >= MIN_ABS_VX]
    if len(arr) == 0:
        return None, 0, 0

    # 按绝对值排序，取 top_ratio
    idx = np.argsort(np.abs(arr))[::-1]
    k = max(1, int(len(arr) * TOP_RATIO))
    strong = arr[idx[:k]]

    med = float(np.median(strong))
    return med, len(arr), len(strong)


def process_slice(events: dv.EventStore):
    try:
        events = events.sliceRate(TARGET_RATE)
    except Exception:
        pass

    frame = np.zeros((height, width), dtype=np.uint8)

    # key = (bx, by, polarity)
    cells = defaultdict(list)
    count_roi = 0

    for e in events:
        x = int(e.x())
        y = int(e.y())
        t = float(e.timestamp())   # us
        p = bool(e.polarity())

        frame[y, x] = 255

        if not (roi_x0 <= x < roi_x1 and roi_y0 <= y < roi_y1):
            continue

        count_roi += 1

        xr = x - roi_x0
        yr = y - roi_y0

        bx = xr // BLOCK
        by = yr // BLOCK

        key = (bx, by, p)
        if len(cells[key]) < MAX_POINTS_PER_BLOCK:
            cells[key].append((xr, yr, t))

    vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (roi_x0, roi_y0), (roi_x1, roi_y1), (255, 0, 0), 1)

    if count_roi < MIN_EVENTS:
        cv2.putText(
            vis,
            f"ROI events: {count_roi} < {MIN_EVENTS}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("ROI median vx", vis)
        return

    vx_values = []

    total_blocks = len(cells)
    fit_ok_blocks = 0

    for _, pts in cells.items():
        vx = fit_horizontal_flow(pts)
        if vx is None:
            continue
        fit_ok_blocks += 1
        vx_values.append(vx)

    median_vx, used_blocks, strong_blocks = robust_top_stat(vx_values)

    if DEBUG_PRINT:
        print(
            f"ROI events={count_roi}, total_blocks={total_blocks}, "
            f"fit_ok={fit_ok_blocks}, used={used_blocks}, strong={strong_blocks}, "
            f"median_vx(px/us)={median_vx}"
        )

    if median_vx is None:
        text = "median_vx: None"
        color = (0, 0, 255)
        median_vx_px_s = None
    else:
        median_vx_px_s = median_vx * 1e6  # px/s
        text = f"median_vx: {median_vx_px_s:.1f} px/s"
        if median_vx > 0:
            color = (0, 255, 0)
        elif median_vx < 0:
            color = (0, 255, 255)
        else:
            color = (255, 255, 255)

    cv2.putText(
        vis,
        text,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        vis,
        f"ROI events: {count_roi}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        vis,
        f"fit_ok: {fit_ok_blocks}, used: {used_blocks}, strong: {strong_blocks}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # 只画一根中心水平箭头
    cx = (roi_x0 + roi_x1) // 2
    cy = (roi_y0 + roi_y1) // 2

    if median_vx is not None:
        arrow_scale = 0.0005  # 由于现在显示 px/s，所以箭头缩放单独设
        dx = median_vx_px_s * arrow_scale
        x2 = int(cx + dx)
        x2 = max(0, min(width - 1, x2))
        cv2.arrowedLine(vis, (cx, cy), (x2, cy), (0, 255, 0), 2, tipLength=0.25)

    cv2.imshow("ROI median vx", vis)


slicer.doEveryTimeInterval(timedelta(microseconds=SLICE_US), process_slice)

while capture.isRunning():
    batch = capture.getNextEventBatch()
    if batch is not None:
        slicer.accept(batch)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()