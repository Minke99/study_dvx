import time
from pathlib import Path
import dv_processing as dv

OUTPUT = Path("recording.aedat4")
DURATION_SEC = 5

def main():
    # 打开第一台找到的相机
    capture = dv.io.camera.open()
    if capture is None:
        raise RuntimeError("没有找到相机，请先确认 DVX 已连接。")

    # 有些相机名像 DVXplorer_DXA00093
    camera_name = capture.getCameraName()
    print(f"camera = {camera_name}")

    # 如果你只想存 events，手动建一个 event-only writer 更清晰
    # DVXplorer 常见分辨率是 640x480；更稳妥的做法是从相机读分辨率
    resolution = capture.getEventResolution()
    writer_config = dv.io.MonoCameraWriter.EventOnlyConfig(camera_name, resolution)
    writer = dv.io.MonoCameraWriter(str(OUTPUT), writer_config)

    print(f"开始录制 {DURATION_SEC} 秒，输出文件: {OUTPUT.resolve()}")
    start = time.time()
    total_packets = 0
    total_events = 0

    try:
        while capture.isRunning() and (time.time() - start < DURATION_SEC):
            events = capture.getNextEventBatch()

            # 官方说明这个接口是非阻塞的；没新数据时会返回 None
            if events is None:
                time.sleep(0.001)
                continue

            writer.writeEvents(events)
            total_packets += 1
            total_events += len(events)

    finally:
        # 文档说明：数据写入完成至少要等 writer 对象销毁后才有保证
        del writer

    print(f"录制结束: packets={total_packets}, events={total_events}")

if __name__ == "__main__":
    main()