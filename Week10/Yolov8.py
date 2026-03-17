# CS 483 - Workshop: YOLOv8 Universal Object Detector 
# โค้ดตัวอย่างการเรียกใช้ YOLO สำหรับตรวจจับวัตถุ 80 ชนิด (COCO Dataset)
# รองรับทั้งภาพนิ่ง, ไฟล์วิดีโอ และกล้อง WebCam

import cv2
from ultralytics import YOLO
import sys

def run_detector():
    # 1. เลือกโหลด Model (แนะนำ 'n' = Nano สำหรับเครื่อ2งทั่วไป หรือ 's' = Small สำหรับความแม่นยำขึ้น)
    # ไฟล์ .pt จะถูกดาวน์โหลดอัตโนมัติในการรันครั้งแรก
    model = YOLO('yolov8n.pt') 

    print("--- YOLOv8 Universal Detector Ready ---")
    print("Select Mode:")
    print("1: Image File")
    print("2: Video File")
    print("3: Real-time Webcam")
    
    choice = input("Enter Choice (1/2/3): ")

    if choice == '1':
        # --- MODE: IMAGE ---
        img_path = input("Enter image path (e.g., photo.jpg): ")
        results = model(img_path)
        for r in results:
            annotated_img = r.plot() # วาด Bounding Box และ Label อัตโนมัติ
            cv2.imshow("YOLO Detection - Image", annotated_img)
            cv2.waitKey(0)

    elif choice == '2':
        # --- MODE: VIDEO FILE ---
        video_path = input("Enter video path (e.g., traffic.mp4): ")
        cap = cv2.VideoCapture(video_path)
        process_video(cap, model)

    elif choice == '3':
        # --- MODE: WEBCAM ---
        print("Starting Webcam... Press 'q' to stop.")
        cap = cv2.VideoCapture(0) # 0 = กล้องหลัก
        process_video(cap, model)
    
    else:
        print("Invalid Choice")

    cv2.destroyAllWindows()

def process_video(cap, model):
    """ฟังก์ชันกลางสำหรับประมวลผลวิดีโอทีละเฟรม"""
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # รัน AI Inference (Stream=True เพื่อประหยัด RAM)
        # conf=0.5 คือเอาเฉพาะสิ่งที่ AI มั่นใจเกิน 50%
        results = model.predict(frame, stream=True, conf=0.50, verbose=False)

        for r in results:
            # ใช้ฟังก์ชัน plot() ของ Ultralytics เพื่อวาดผลลัพธ์สวยๆ
            annotated_frame = r.plot()
            
            # แสดงจำนวนวัตถุที่เจอในเฟรมนั้น (Optional)
            count = len(r.boxes)
            cv2.putText(annotated_frame, f"Objects Detected: {count}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("YOLOv8 Video Analytics", annotated_frame)

        # กด 'q' เพื่อเลิก
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()

if __name__ == "__main__":
    # ตรวจสอบการติดตั้ง library ก่อนรัน
    try:
        run_detector()
    except Exception as e:
        print(f"Error: {e}")
        print("Please install: pip install ultralytics opencv-python")