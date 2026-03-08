import numpy as np
import cv2
import dv_processing as dv
from view_event_frame import VisionNode

# =========================
# 参数
# =========================
RECORDING_PATH = "recording.aedat4"

acc_params = {
    "eventContribution": 0.25,
    "ignorePolarity": False,
    "neutralPotential": 0.0,
    "decay": 1e-6
}


def compute_global_flow(prev_img, curr_img):
    """
    输入两张灰度图，输出：
    - dense flow: H x W x 2
    - global_u, global_v: 全局平均光流
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_img,
        curr_img,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )

    # flow[..., 0] 是 x 方向
    # flow[..., 1] 是 y 方向
    u = flow[..., 0]
    v = flow[..., 1]

    global_u = np.mean(u)
    global_v = np.mean(v)

    return flow, global_u, global_v


def draw_flow_arrows(img, flow, step=16):
    """
    在图像上稀疏画一些光流箭头，方便看结果
    """
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape

    for y in range(0, h, step):
        for x in range(0, w, step):
            fx, fy = flow[y, x]
            end_point = (int(x + fx), int(y + fy))
            cv2.arrowedLine(vis, (x, y), end_point, (0, 255, 0), 1, tipLength=1)

    return vis


if __name__ == "__main__":
    reader = dv.io.MonoCameraRecording(RECORDING_PATH)
    width, height = reader.getEventResolution()

    cam_params = {
        "width": width,
        "height": height
    }

    node = VisionNode(cam_params, acc_params)

    prev_img = None

    cv2.namedWindow("Accumulated Frame", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Dense Flow", cv2.WINDOW_NORMAL)

    while reader.isRunning():
        events = reader.getNextEventBatch()
        if events is None:
            continue

        # 1. 用你的 VisionNode 生成 accumulate 图像
        curr_img = node.process_events(events)

        # 确保是 uint8 灰度图
        if curr_img.dtype != np.uint8:
            curr_show = cv2.normalize(curr_img, None, 0, 255, cv2.NORM_MINMAX)
            curr_show = curr_show.astype(np.uint8)
        else:
            curr_show = curr_img.copy()

        cv2.imshow("Accumulated Frame", curr_show)

        # 2. 前后两帧做 dense optical flow
        if prev_img is not None:
            flow, global_u, global_v = compute_global_flow(prev_img, curr_show)

            vis = draw_flow_arrows(curr_show, flow, step=20)

            # 画一个全局光流箭头
            h, w = curr_show.shape
            center = (w // 2, h // 2)
            scale = 20.0
            end_global = (
                int(center[0] + global_u * scale),
                int(center[1] + global_v * scale)
            )
            cv2.arrowedLine(vis, center, end_global, (0, 0, 255), 2, tipLength=0.25)

            text = f"Global flow: u={global_u:.3f}, v={global_v:.3f}"
            cv2.putText(vis, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("Dense Flow", vis)

        prev_img = curr_show

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cv2.destroyAllWindows()    