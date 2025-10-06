import cv2
import os

video_path = "input_video/fixedtopview.mp4"


frame_number = 100

# Đường dẫn lưu ảnh output
output_folder = "frames"
os.makedirs(output_folder, exist_ok=True)
output_path = os.path.join(output_folder, f"frame_{frame_number}.jpg")

# Mở video
cap = cv2.VideoCapture(video_path)

cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

# Đọc frame
ret, frame = cap.read()

if ret:
    cv2.imwrite(output_path, frame)
    print(f" Đã lưu frame {frame_number} tại: {output_path}")
else:
    print(f"Không thể đọc frame {frame_number}")

cap.release()
