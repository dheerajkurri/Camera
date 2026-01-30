import cv2
import platform
import sys
import time
import os

# ==========================
# 1. Detect Operating System
# ==========================
def get_os_info():
    return f"{platform.system()} {platform.release()}"

# ==========================
# 2. Initialize Webcam (Windows Fix)
# ==========================
def init_webcam(index=0, width=640, height=480):
    if platform.system() == "Windows":
        cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cam = cv2.VideoCapture(index)

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cam.isOpened():
        print("[ERROR] Webcam not detected.")
        return None

    print("[INFO] Webcam initialized.")
    return cam

# ==========================
# 3. Load DNN Face Detector
# ==========================
def load_face_detector():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))

        model = os.path.join(base_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        config = os.path.join(base_dir, "deploy.prototxt")

        net = cv2.dnn.readNetFromCaffe(config, model)
        print("[INFO] DNN face detector loaded.")
        return net
    except Exception as e:
        print("[ERROR] Failed to load DNN model:", e)
        return None


# ==========================
# 4. Face Detection Loop
# ==========================
def run_face_detection():
    print("========================================")
    print("     FACE DETECTION SYSTEM (DNN)        ")
    print("========================================")
    print(f"[INFO] OS : {get_os_info()}")

    cam = init_webcam(0)
    if cam is None:
        sys.exit(1)

    net = load_face_detector()
    if net is None:
        cam.release()
        sys.exit(1)

    prev_time = 0
    CONFIDENCE_THRESHOLD = 0.5

    print("[INFO] Press 'q' to quit.")

    while True:
        ret, frame = cam.read()
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )

        net.setInput(blob)
        detections = net.forward()

        face_count = 0

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > CONFIDENCE_THRESHOLD:
                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                x1, y1, x2, y2 = box.astype("int")
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                face_count += 1

        current_time = time.time()
        fps = int(1 / (current_time - prev_time)) if prev_time else 0
        prev_time = current_time

        cv2.putText(frame, f"Faces: {face_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS: {fps}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("DNN Face Detection (Windows)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("[INFO] Program ended.")

# ==========================
# Entry Point
# ==========================
if __name__ == "__main__":
    run_face_detection()
