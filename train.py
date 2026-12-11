# train.py — 표정 분류(happy·sad·normal) 학습 코드 (직접 작성)
# 실행: conda activate yolo-cls → cd 실습폴더 → python train.py
# 참고: https://docs.ultralytics.com/modes/train/

from ultralytics import YOLO
model = YOLO("yolo11n-cls.pt")
if __name__ == "__main__":
    model.train(data="dataset",
                epochs=50, 
                batch=16,
                imgsz=256,
                device=0,
                seed=0,
                name="exp2")