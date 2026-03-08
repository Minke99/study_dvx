import numpy as np
import cv2
import dv_processing as dv
from view_event_frame import VisionNode

# =========================
# 参数
# =========================
RECORDING_PATH = "recording.aedat4"

ACC_PARAMS = {
    "eventContribution": 0.25,
    "ignorePolarity": False,
    "neutralPotential": 0.0,
    "decay": 1e-6
}

FEATURE_PARAMS = dict(
    maxCorners=300,
    qualityLevel=0.01,
    minDistance=7,
    blockSize=7
)

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
)

REDETECT_INTERVAL = 5
MIN_TRACKED_POINTS = 30


def to_uint8_gray(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    out = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return out.astype(np.uint8)


def detect_features(gray: np.ndarray):
    pts = cv2.goodFeaturesToTrack(gray, mask=None, **FEATURE_PARAMS)
    return pts


def compute_global_flow(prev_pts, curr_pts):
    """
    prev_pts, curr_pts: Nx1x2
    返回全局平均位移
    """
    if prev_pts is None or curr_pts is None or len(prev_pts) == 0:
        return 0.0, 0.0

    delta = curr_pts - prev_pts
    dx = delta[:, 0, 0]
    dy = delta[:, 0, 1]

    global_dx = float(np.median(dx))
    global_dy = float(np.median(dy))
    return global_dx, global_dy


def draw_tracks(gray, prev_pts, curr_pts, global_dx, global_dy):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if prev_pts is not None and curr_pts is not None:
        for p0, p1 in zip(prev_pts, curr_pts):
            x0, y0 = p0.ravel()
            x1, y1 = p1.ravel()
            cv2.line(vis, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 1)
            cv2.circle(vis, (int(x1), int(y1)), 2, (0, 0, 255), -1)

    h, w = gray.shape
    center = (w // 2, h // 2)
    end_pt = (int(center[0] + 10 * global_dx), int(center[1] + 10 * global_dy))
    cv2.arrowedLine(vis, center, end_pt, (255, 0, 0), 2, tipLength=0.25)

    text = f"Global flow dx={global_dx:.2f}, dy={global_dy:.2f}"
    cv2.putText(vis, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    return vis


if __name__ == "__main__":
    reader = dv.io.MonoCameraRecording(RECORDING_PATH)
    width, height = reader.getEventResolution()

    cam_params = {
        "width": width,
        "height": height
    }

    node = VisionNode(cam_params, ACC_PARAMS)

    prev_gray = None
    prev_pts = None
    frame_idx = 0

    cv2.namedWindow("Accumulated Frame", cv2.WINDOW_NORMAL)
    cv2.namedWindow("LK Tracks", cv2.WINDOW_NORMAL)

    while reader.isRunning():
        events = reader.getNextEventBatch()
        if events is None:
            continue

        curr_img = node.process_events(events)
        curr_gray = to_uint8_gray(curr_img)

        cv2.imshow("Accumulated Frame", curr_gray)

        if prev_gray is None:
            prev_gray = curr_gray
            prev_pts = detect_features(prev_gray)
            frame_idx += 1
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            continue

        need_redetect = (
            prev_pts is None
            or len(prev_pts) < MIN_TRACKED_POINTS
            or frame_idx % REDETECT_INTERVAL == 0
        )

        if need_redetect:
            prev_pts = detect_features(prev_gray)

        if prev_pts is not None and len(prev_pts) > 0:
            curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, prev_pts, None, **LK_PARAMS
            )

            if curr_pts is not None and status is not None:
                good_new = curr_pts[status.flatten() == 1].reshape(-1, 1, 2)
                good_old = prev_pts[status.flatten() == 1].reshape(-1, 1, 2)

                global_dx, global_dy = compute_global_flow(good_old, good_new)
                vis = draw_tracks(curr_gray, good_old, good_new, global_dx, global_dy)

                cv2.imshow("LK Tracks", vis)

                prev_pts = good_new
            else:
                prev_pts = detect_features(curr_gray)
                cv2.imshow("LK Tracks", cv2.cvtColor(curr_gray, cv2.COLOR_GRAY2BGR))
        else:
            prev_pts = detect_features(curr_gray)
            cv2.imshow("LK Tracks", cv2.cvtColor(curr_gray, cv2.COLOR_GRAY2BGR))

        prev_gray = curr_gray
        frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cv2.destroyAllWindows()