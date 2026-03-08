import numpy as np
import cv2
import dv_processing as dv
from view_event_frame import VisionNode

RECORDING_PATH = "recording.aedat4"

acc_params = {
    "eventContribution": 0.25,
    "ignorePolarity": False,
    "neutralPotential": 0.0,
    "decay": 1e-6
}


def compute_global_flow(prev_img, curr_img):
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


def draw_flow_arrows(img, flow, step=20):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape

    for y in range(0, h, step):
        for x in range(0, w, step):
            fx, fy = flow[y, x]
            end_point = (int(x + fx), int(y + fy))
            cv2.arrowedLine(vis, (x, y), end_point, (0, 255, 0), 1, tipLength=0.3)

    return vis


def compute_ttc_map(flow, min_radial=0.05, max_ttc=100.0):
    h, w = flow.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    ys, xs = np.mgrid[0:h, 0:w]
    rx = xs - cx
    ry = ys - cy

    r = np.sqrt(rx**2 + ry**2) + 1e-6

    u = flow[..., 0]
    v = flow[..., 1]

    radial_flow = (u * rx + v * ry) / r
    valid_mask = radial_flow > min_radial

    ttc_map = np.full((h, w), np.nan, dtype=np.float32)
    ttc_map[valid_mask] = r[valid_mask] / (radial_flow[valid_mask] + 1e-6)
    ttc_map[valid_mask] = np.clip(ttc_map[valid_mask], 0, max_ttc)

    return ttc_map, radial_flow, valid_mask


def compute_global_ttc(ttc_map, valid_mask):
    if not np.any(valid_mask):
        return None

    vals = ttc_map[valid_mask]
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        return None

    return float(np.median(vals))


def visualize_ttc_heatmap(gray_img, ttc_map, valid_mask, max_ttc=100.0):
    base = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)

    vis = np.zeros_like(gray_img, dtype=np.uint8)

    if np.any(valid_mask):
        ttc_vis = np.zeros_like(ttc_map, dtype=np.float32)
        ttc_vis[valid_mask] = 255.0 * (1.0 - ttc_map[valid_mask] / max_ttc)
        ttc_vis = np.clip(ttc_vis, 0, 255).astype(np.uint8)
        vis = ttc_vis

    heatmap = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    heatmap[~valid_mask] = 0

    overlay = cv2.addWeighted(base, 0.65, heatmap, 0.35, 0)

    return overlay, heatmap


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
    cv2.namedWindow("TTC Heatmap Overlay", cv2.WINDOW_NORMAL)
    cv2.namedWindow("TTC Heatmap Only", cv2.WINDOW_NORMAL)

    while reader.isRunning():
        events = reader.getNextEventBatch()
        if events is None:
            continue

        curr_img = node.process_events(events)

        if curr_img.dtype != np.uint8:
            curr_show = cv2.normalize(curr_img, None, 0, 255, cv2.NORM_MINMAX)
            curr_show = curr_show.astype(np.uint8)
        else:
            curr_show = curr_img.copy()

        cv2.imshow("Accumulated Frame", curr_show)

        if prev_img is not None:
            flow, global_u, global_v = compute_global_flow(prev_img, curr_show)

            # 光流箭头图
            vis_flow = draw_flow_arrows(curr_show, flow, step=20)

            h, w = curr_show.shape
            center = (w // 2, h // 2)
            scale = 20.0
            end_global = (
                int(center[0] + global_u * scale),
                int(center[1] + global_v * scale)
            )
            cv2.arrowedLine(vis_flow, center, end_global, (0, 0, 255), 2, tipLength=0.25)

            text_flow = f"Global flow: u={global_u:.3f}, v={global_v:.3f}"
            cv2.putText(vis_flow, text_flow, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("Dense Flow", vis_flow)

            # TTC
            ttc_map, radial_flow, valid_mask = compute_ttc_map(
                flow,
                min_radial=0.05,
                max_ttc=80.0
            )

            global_ttc = compute_global_ttc(ttc_map, valid_mask)

            overlay, heatmap = visualize_ttc_heatmap(
                curr_show,
                ttc_map,
                valid_mask,
                max_ttc=80.0
            )

            if global_ttc is not None:
                text_ttc = f"Median TTC: {global_ttc:.2f} frames"
            else:
                text_ttc = "Median TTC: N/A"

            cv2.putText(overlay, text_ttc, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("TTC Heatmap Overlay", overlay)
            cv2.imshow("TTC Heatmap Only", heatmap)

        prev_img = curr_show

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cv2.destroyAllWindows()