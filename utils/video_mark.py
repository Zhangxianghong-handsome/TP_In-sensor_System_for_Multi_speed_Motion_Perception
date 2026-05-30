import os
import cv2
import numpy as np

def data_init(video_path="./dataset/video", video_mark_path="./dataset/video_mark"):
    if not os.path.exists(video_mark_path):
        os.makedirs(video_mark_path, exist_ok=True)
        print(f"[创建] video_mark输出目录：{video_mark_path}")

    exts = {'.mp4', '.avi', '.mov', '.mkv'}
    video_files = [f for f in os.listdir(video_path)
                   if os.path.splitext(f.lower())[1] in exts]

    if not video_files:
        print("⚠️ 未在输入目录中找到视频文件。")
        return

    R_MIN = 100

    for vid_name in video_files:
        in_path = os.path.join(video_path, vid_name)
        out_path = os.path.join(video_mark_path, vid_name)

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            print(f"[跳过] 无法打开视频：{vid_name}")
            continue

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 25.0

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height), isColor=False)

        print(f"[处理中] {vid_name} ({width}x{height} @ {fps:.2f}fps)")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            b, g, r = cv2.split(frame)
            red_mask = (r > R_MIN) & (r > g) & (r > b)
            red_mask = red_mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask = np.zeros((height, width), dtype=np.uint8)
            for cnt in contours:
                cv2.drawContours(mask, [cnt], -1, 255, thickness=-1)
            writer.write(mask)
        cap.release()
        writer.release()
        print(f"[完成] 输出视频：{out_path}")

    print("✅ 所有视频mask处理完成。")

