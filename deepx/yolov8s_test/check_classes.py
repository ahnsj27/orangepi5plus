import onnx
import ast

# ONNX 모델 로드
model = onnx.load("yolov8s.onnx")

# 메타데이터 프로퍼티 추출
metadata = {prop.key: prop.value for prop in model.metadata_props}

# 'names' 키에 저장된 클래스 리스트 확인
if 'names' in metadata:
    names_dict = ast.literal_eval(metadata['names'])
    print("\n[성공] 모델 내부에서 찾은 클래스 리스트:")
    for class_id, class_name in names_dict.items():
        print(f"ID {class_id}: {class_name}")
else:
    print("\n모델 메타데이터에 클래스 이름 정보가 없습니다. (기본 COCO일 확률이 높습니다)")
