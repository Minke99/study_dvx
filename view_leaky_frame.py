import dv_processing as dv
import cv2


class VisionNode:
    def __init__(self, cam_params, acc_params):
        self.cam_params = cam_params
        self.acc_params = acc_params
        self.accumulator = None
        self.prev_edge_image = None

        self.initialize_accumulator()

    def initialize_accumulator(self):
        self.accumulator = dv.EdgeMapAccumulator(
            (self.cam_params["width"], self.cam_params["height"]),
            self.acc_params["eventContribution"],
            self.acc_params["ignorePolarity"],
            self.acc_params["neutralPotential"],
            self.acc_params["decay"]
        )
        print("Accumulator initialized.")

    def process_events(self, events):
        """
        events: dv.EventStore
        """
        self.accumulator.accept(events)
        frame = self.accumulator.generateFrame()
        curr_edge_image = frame.image

        self.prev_edge_image = curr_edge_image.copy()
        return curr_edge_image


if __name__ == "__main__":
    recording_path = "recording.aedat4"

    # 打开录制文件
    reader = dv.io.MonoCameraRecording(recording_path)

    resolution = reader.getEventResolution()
    width, height = resolution

    cam_params = {
        "width": width,
        "height": height
    }

    acc_params = {
        "eventContribution": 0.25,
        "ignorePolarity": False,
        "neutralPotential": 0.0,
        "decay": 1e-6
    }

    node = VisionNode(cam_params, acc_params)

    cv2.namedWindow("Edge Image", cv2.WINDOW_NORMAL)

    while reader.isRunning():
        events = reader.getNextEventBatch()

        if events is None:
            continue

        # 用你的类结构处理 events
        img = node.process_events(events)

        cv2.imshow("Edge Image", img)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cv2.destroyAllWindows()