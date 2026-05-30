import os
import cv2

def videos_to_frames(input_dir="./dataset/video", output_dir="./dataset/video_frame", frame_rate=None):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"[创建] 输出目录: {output_dir}")
    else:
        print(f"[存在] 输出目录: {output_dir}")
        return

    exts = {'.mp4', '.avi', '.mov', '.mkv'}
    video_files = [f for f in os.listdir(input_dir) if os.path.splitext(f.lower())[1] in exts]

    if not video_files:
        print("⚠️ 输入文件夹未找到视频文件")
        return

    for vid_name in video_files:
        in_path = os.path.join(input_dir, vid_name)
        vid_base = os.path.splitext(vid_name)[0]
        vid_out_dir = os.path.join(output_dir, f"{vid_base}_frames")
        os.makedirs(vid_out_dir, exist_ok=True)
        print(f"[处理] {vid_name} -> {vid_out_dir}")

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            print(f"[错误] 无法打开视频: {vid_name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"[信息] 视频总帧数: {total_frames}, 帧率: {video_fps}")

        count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_rate is None or (count % max(1, int(video_fps / frame_rate)) == 0):
                frame_filename = os.path.join(vid_out_dir, f"frame_{saved_count:06d}.jpg")
                cv2.imwrite(frame_filename, frame)
                saved_count += 1

            count += 1

        cap.release()
        print(f"[完成] 共保存 {saved_count} 帧到 {vid_out_dir}")

    print("✅ 所有视频拆帧完成")

def frames_init():
    videos_to_frames(input_dir="./dataset/video", output_dir="./dataset/video_frame")
    videos_to_frames(input_dir="./dataset/video_mark", output_dir="./dataset/video_mark_frame")

