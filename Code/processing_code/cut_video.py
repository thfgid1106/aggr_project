import cv2
import os

def capture_frames(video_path, output_folder, frames_per_second=30):
    # 출력 폴더 생성
    os.makedirs(output_folder, exist_ok=True)

    # 동영상 파일 열기
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return

    # 동영상 정보 가져오기
    fps = cap.get(cv2.CAP_PROP_FPS)  # 원본 동영상의 FPS
    if fps == 0:
        print("Error: FPS of the video is 0 or unavailable.")
        cap.release()
        return

    print(f"Original Video FPS: {fps}")

    frame_interval = int(fps / frames_per_second)  # 저장 간격 계산
    frame_interval = max(1, frame_interval)  # 최소 1프레임 간격
    print(f"Frame Interval: {frame_interval}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 전체 프레임 수
    print(f"Total Frames in Video: {total_frames}")

    saved_frames = 0  # 저장된 프레임 개수
    frame_idx = 0  # 현재 프레임 인덱스

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video or failed to read frame.")
            break

        # 1초당 지정된 수의 프레임을 저장
        if frame_idx % frame_interval == 0:
            frame_file = os.path.join(output_folder, f"frame_{saved_frames:04d}.jpg")
            cv2.imwrite(frame_file, frame)
            print(f"Saved: {frame_file}")
            saved_frames += 1

        frame_idx += 1

    # 자원 해제
    cap.release()
    print(f"Capture completed. Total frames saved: {saved_frames}")

# 사용 예시
video_path = "C:/Users/SHLab/Desktop/HS/Project/2024/clinker/clinker/clinker.mp4"  # 동영상 파일 경로
output_folder = "C:/Users/SHLab/Desktop/HS/Project/2024/clinker/clinker/video"  # 프레임 저장 폴더
capture_frames(video_path, output_folder, frames_per_second=30)