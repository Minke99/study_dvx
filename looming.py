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


def compute_divergence(flow):
    u = flow[..., 0]
    v = flow[..., 1]

    du_dx = cv2.Sobel(u, cv2.CV_64F, 1, 0, ksize=3)
    dv_dy = cv2.Sobel(v, cv2.CV_64F, 0, 1, ksize=3)

    divergence = du_dx + dv_dy
    mean_div = np.mean(divergence)

    return divergence, mean_div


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
            cv2.arrowedLine(vis, (x, y), end_point, (0, 255, 0), 1, tipLength=0.3)

    return vis


def analyze_flow(flow):
    h, w = flow.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    ys, xs = np.mgrid[0:h, 0:w]
    rx = xs - cx
    ry = ys - cy
    r = np.sqrt(rx**2 + ry**2) + 1e-6

    u = flow[..., 0]
    v = flow[..., 1]

    # 1) 平移
    mean_u = np.mean(u)
    mean_v = np.mean(v)

    # 2) 径向流（检测膨胀/收缩）
    radial_flow = (u * rx + v * ry) / r
    expansion_score = np.mean(radial_flow)

    # 3) TTC
    valid = radial_flow > 0.05
    ttc_map = np.full((h, w), np.nan, dtype=np.float64)
    global_ttc = None

    if np.sum(valid) > 50:
        ttc_map[valid] = r[valid] / (radial_flow[valid] + 1e-6)
        global_ttc = np.nanmedian(ttc_map)

    return {
        "mean_u": mean_u,
        "mean_v": mean_v,
        "expansion_score": expansion_score,
        "global_ttc": global_ttc,
        "radial_flow": radial_flow,
        "ttc_map": ttc_map
    }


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

        # 1. 用 VisionNode 生成 accumulate 图像
        curr_img = node.process_events(events)

        # 确保是 uint8 灰度图
        if curr_img.dtype != np.uint8:
            curr_show = cv2.normalize(curr_img, None, 0, 255, cv2.NORM_MINMAX)
            curr_show = curr_show.astype(np.uint8)
        else:
            curr_show = curr_img.copy()

        cv2.imshow("Accumulated Frame", curr_show)

        # 2. 只有存在上一帧时才能计算光流
        if prev_img is not None:
            flow, global_u, global_v = compute_global_flow(prev_img, curr_show)

            vis = draw_flow_arrows(curr_show, flow, step=20)

            # 分析光流
            result = analyze_flow(flow)
            mean_u = result["mean_u"]
            mean_v = result["mean_v"]
            expansion_score = result["expansion_score"]
            global_ttc = result["global_ttc"]

            # 散度
            _, mean_div = compute_divergence(flow)

            # 状态判断
            state = "Neutral"
            if expansion_score > 0.1:
                state = "Expanding"
            elif expansion_score < -0.1:
                state = "Contracting"

            # 画全局平均光流箭头
            h, w = curr_show.shape
            center = (w // 2, h // 2)
            scale = 20.0
            end_global = (
                int(center[0] + mean_u * scale),
                int(center[1] + mean_v * scale)
            )
            cv2.arrowedLine(vis, center, end_global, (0, 0, 255), 2, tipLength=0.25)

            # 写字
            text1 = f"Translation: u={mean_u:.3f}, v={mean_v:.3f}"
            text2 = f"Scale: {state}, score={expansion_score:.3f}"
            text3 = f"Divergence: {mean_div:.3f}"

            cv2.putText(vis, text1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(vis, text2, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(vis, text3, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if global_ttc is not None and np.isfinite(global_ttc):
                text4 = f"TTC: {global_ttc:.2f} frames"
            else:
                text4 = "TTC: N/A"

            cv2.putText(vis, text4, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("Dense Flow", vis)

        prev_img = curr_show

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cv2.destroyAllWindows()