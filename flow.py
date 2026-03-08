import dv_processing as dv
import numpy as np
import cv2
from datetime import timedelta

capture = dv.io.camera.open()
if capture is None:
    raise RuntimeError("No event camera found")
if not capture.isEventStreamAvailable():
    raise RuntimeError("Camera has no event stream")

width, height = capture.getEventResolution()
print("Camera resolution:", (width, height))

# ===== 参数 =====
SLICE_US = 15000          # 每 10 ms 一帧
TARGET_RATE = 100000      # 限流，避免 Python 太慢
MIN_EVENTS = 1000         # 太少就不算 flow
DRAW_STEP = 32            # 每隔多少像素画一个箭头
FLOW_SCALE = 3.0          # 箭头长度缩放

slicer = dv.EventStreamSlicer()
prev_frame = None

def events_to_frame(events):
    frame = np.zeros((height, width), dtype=np.uint8)

    count = 0
    for e in events:
        x = int(e.x())
        y = int(e.y())
        frame[y, x] = 255
        count += 1

    return frame, count

def process_slice(events: dv.EventStore):
    global prev_frame

    frame, count = events_to_frame(events)

    # 做一点平滑，不然二值 event frame 太稀疏
    frame_blur = cv2.GaussianBlur(frame, (5, 5), 0)

    vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    if prev_frame is not None and count >= MIN_EVENTS:
        prev_blur = cv2.GaussianBlur(prev_frame, (5, 5), 0)

        flow = cv2.calcOpticalFlowFarneback(
            prev_blur,
            frame_blur,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=31,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=0
        )

        # 稀疏画箭头
        for y in range(DRAW_STEP // 2, height, DRAW_STEP):
            for x in range(DRAW_STEP // 2, width, DRAW_STEP):
                fx, fy = flow[y, x]

                mag = np.hypot(fx, fy)
                if mag < 0.3:
                    continue

                x2 = int(x + fx * FLOW_SCALE)
                y2 = int(y + fy * FLOW_SCALE)

                if 0 <= x2 < width and 0 <= y2 < height:
                    cv2.arrowedLine(vis, (x, y), (x2, y2), (0, 255, 0), 1, tipLength=0.3)

    cv2.imshow("event frame + Farneback flow", vis)
    prev_frame = frame_blur

slicer.doEveryTimeInterval(timedelta(microseconds=SLICE_US), process_slice)

while capture.isRunning():
    batch = capture.getNextEventBatch()
    if batch is None:
        continue

    try:
        batch = batch.sliceRate(TARGET_RATE)
    except Exception:
        pass

    slicer.accept(batch)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()