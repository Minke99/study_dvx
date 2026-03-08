import dv_processing as dv
import cv2

# 打开相机
capture = dv.io.camera.open()

if capture is None:
    raise RuntimeError("No event camera found")

resolution = capture.getEventResolution()

# event accumulator (把event变成图像)
accumulator = dv.Accumulator(resolution)

print("Camera started:", resolution)

while True:

    events = capture.getNextEventBatch()

    if events is not None:

        accumulator.accept(events)

        frame = accumulator.generateFrame()

        image = frame.image

        cv2.imshow("Events", image)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()