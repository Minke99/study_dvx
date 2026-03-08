import numpy as np
import cv2
import dv_processing as dv

reader = dv.io.MonoCameraRecording("recording.aedat4")

resolution = reader.getEventResolution()
width, height = resolution

frame = np.zeros((height, width), dtype=np.int16)

window_us = 30000  # 50ms
start_ts = None

cv2.namedWindow("event frame", cv2.WINDOW_NORMAL)

while reader.isRunning():

    events = reader.getNextEventBatch()
    if events is None:
        continue

    for e in events:

        ts = e.timestamp()

        if start_ts is None:
            start_ts = ts

        # 时间窗口结束 → 显示一帧
        if ts - start_ts > window_us:

            img = np.full((height, width), 255, dtype=np.uint8)  # 背景白色

            img[frame > 0] = 128  # ON event -> 灰色
            img[frame < 0] = 0    # OFF event -> 黑色

            cv2.imshow("event frame", img)

            key = cv2.waitKey(1)
            if key == 27 or key == ord('q'):
                cv2.destroyAllWindows()
                exit()

            frame.fill(0)
            start_ts = ts

        x = e.x()
        y = e.y()

        if e.polarity():
            frame[y, x] += 1
        else:
            frame[y, x] -= 1

cv2.destroyAllWindows()