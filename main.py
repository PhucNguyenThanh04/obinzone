import cv2
import numpy as np
from ultralytics import YOLO
import math
from utilis import YOLO_Detection, label_detection, draw_working_areas, polygon_center


# def setup_device():
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")
#     return device

def load_yolo_model():
    model = YOLO("best.pt")
    # model.to(device)
    model.nms = 0.5
    print(f"Model classes: {model.names}")
    return model

def initialize_variables(num_areas):
    time_in_area = {index: 0 for index in range(num_areas)}
    entry_time = {}
    return time_in_area, entry_time

def process_frame(model, frame, working_area, time_in_area, entry_time, frame_cnt, frame_duration):
    boxes, classes, names, confidences, ids = YOLO_Detection(model, frame, conf=0.05, mode="track")
    polygon_detections = [False] * len(working_area)

    for box, cls, id in zip(boxes, classes, ids):
        center_point = calculate_center(box)
        label_detection(frame=frame, text=f"{names[int(cls)]}, {int(id)}", tbox_color=(255, 144, 30), left=box[0],
                        top=box[1], bottom=box[2], right=box[3])

        for index, pos in enumerate(working_area):
            if cv2.pointPolygonTest(np.array(pos, dtype=np.int32), center_point, False) >= 0:
                polygon_detections[index] = True
                track_time(id, index, frame_cnt, entry_time, time_in_area, frame_duration)

    draw_polygons(frame, working_area, polygon_detections)
    display_time_overlay(frame, time_in_area)


def calculate_center(box):
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return int(center_x), int(center_y)


def track_time(id, index, frame_cnt, entry_time, time_in_area, frame_duration):
    if id not in entry_time:
        entry_time[id] = (frame_cnt, index)
    else:
        start_frame, area_index = entry_time[id]
        if area_index != index:
            time_in_area[area_index] += frame_duration
            print(f"Object ID {id} left Area {area_index + 1}. Time counted: {time_in_area[area_index]:.2f}s")
            entry_time[id] = (frame_cnt, index)
        else:
            time_in_area[area_index] += frame_duration
            if area_index == 5:
                print(f"Object ID {id} is in Area 6. Time counted: {time_in_area[area_index]:.2f}s")


def draw_polygons(frame, working_area, polygon_detections):
    for index, pos in enumerate(working_area):

        color = (0, 255, 0) if polygon_detections[index] else (0, 0, 255)
        draw_working_areas(frame=frame, area=pos, index=index, color=color)


def display_time_overlay(frame, time_in_area):
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (250, 250), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

    for index, time_spent in time_in_area.items():
        text = f"Ghe {index + 1}: {round(time_spent)}s"
        pos = (15, 30 + index * 30)
        # cv2.putText(frame, f"Cabin {index + 1}: {round(time_spent)}s", (15, 30 + index * 30),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (215 , 12 , 0), 1, cv2.LINE_AA)
        cv2.putText(frame, text, pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)

        # Chữ trắng sau (thickness nhỏ hơn)
        cv2.putText(frame, text, pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def main(source_video):
    # device = setup_device()
    model = load_yolo_model()
    working_area = [
        [(649, 5), (657, 119), (388, 115), (387, 5)],
        [(651, 140), (650, 282), (385, 273), (384, 129)],
        [(386, 296), (648, 305), (652, 421), (386, 419)],
        [(85, 9), (336, 3), (336, 111), (88, 94)],
        [(346, 136), (353, 267), (100, 278), (98, 116)],
        [(97, 295), (93, 426), (351, 422), (350, 297)]
    ]
    time_in_area, entry_time = initialize_variables(len(working_area))

    cap = cv2.VideoCapture(source_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = math.ceil(1000 / fps)
    frame_cnt = 0
    frame_duration = 1.0 / fps

    # fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # out = cv2.VideoWriter('output_video/results.mp4', fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_cnt += 1
        process_frame(model, frame, working_area, time_in_area, entry_time, frame_cnt, frame_duration)

        # out.write(frame)

        # Display the frame
        cv2.imshow('Frame', frame)
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    # out.release()  # Release the VideoWriter
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(source_video="input_video/fixedtopview.mp4")
