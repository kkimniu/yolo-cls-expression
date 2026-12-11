# test.py — 최종 모델 선택 후 test 평가 (직접 작성, 딱 한 번만 실행)
# 실행: conda activate yolo-cls → cd 실습폴더 → python test.py
# 참고: https://docs.ultralytics.com/modes/val/
#
# 평가할 모델 3개:
#   runs/classify/exp1/weights/best.pt
#   runs/classify/exp2/weights/best.pt
#   runs/classify/exp3/weights/best.pt

# 아래 YOLO("...") 경로를 exp1 · exp2 · exp3 으로 바꿔가며 한 번씩 실행

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/classify/exp3/weights/best.pt")
    result = model.val(data="dataset",
                       split="test",
                       imgsz=256,
                       device=0)
    print("test 정확도:", result.top1)