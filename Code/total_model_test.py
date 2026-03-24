'''
작성일: 241106
작성자: 탁성대
1. process:
    - 차종 확인 -> 입출차 확인 ->
                                        - (덤프일시) 적재함 Crop -> 골재 종류 분류 -> # return 입출차, 차종, 골재 종류, 적재량(추후 데이터 확인 시 추가 예정)
                                        - (아닐 시) # return 입출차, 차종
2. pred target:
    - 폴더 명으로 라벨링 된 데이터 셋(아래 구조로 되어 있다. , 폴더명 한글로 되어 있음)
    - 이현우 프로님이 올려두심
    - Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\촬영 사진

3. final:
    - 현재 4개의 모델의 각각 인식률, 모든 process 최종 인식률 test
    - [데이터셋 구조]
    - test dir
            - dump
                    - in
                            - 25mm
                            - cover
                            - empty
                            -  sand

                    - out
                            - 25mm
                            - cover
                            - empty
                            -  sand

            - not_dump
                    - in

                    - out
'''
import copy
import os
import tensorflow as tf
import tqdm
import shutil
import numpy as np
import cv2
from Crop.yolo_cropper import ObjectCropper
from keras.preprocessing import image
import time

dataset_dir = r"C:\Users\HelloWorld\Desktop\아세아오인식\241120오인식"

car_type_labels = ['dump', 'not_dump']
car_type_model = tf.keras.models.load_model(r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\241107_car_type_clsf.h5") # 차종 모델

in_out_labels = ["in", "out"]
in_out_model = tf.keras.models.load_model(r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\241107_car_in_out_clsf.h5") # 차량 입출차 모델

cropper = ObjectCropper(model_path=r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\cargo_crop.pt")  # YOLOv8 적재함 Crop 모델

aggr_labels = ['25mm', 'cover', 'empty', 'sand']
# aggr_model = tf.keras.models.load_model(r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\241107_aggr_clsf.h5") # 골재 분류 모델
aggr_model = tf.keras.models.load_model(r"Z:\SANHA_ICT_DATA\02.AGGR_(aggregate)\models\241108_aggr_proc_clsf.h5") # 골재 분류 모델 전처리

# 골재 분류 후 적재량 체크 모델 추가 예정
value_model = None

# wrong data save dir
wrong_dir = fr"{os.path.dirname(dataset_dir)}\wrong_data_{os.path.basename(dataset_dir)}"
if not os.path.exists(wrong_dir):
    for i in aggr_labels:
        os.makedirs(os.path.join(wrong_dir, i), exist_ok=True)
        print(f"{os.path.join(wrong_dir, i)}폴더를 생성 하였습니다.")
    for i in in_out_labels:
        os.makedirs(os.path.join(wrong_dir, i), exist_ok=True)
        print(f"{os.path.join(wrong_dir, i)}폴더를 생성 하였습니다.")
    for i in car_type_labels:
        os.makedirs(os.path.join(wrong_dir, i), exist_ok=True)
        print(f"{os.path.join(wrong_dir, i)}폴더를 생성 하였습니다.")

def init_Predict():
    init_image = "models/init_image.jpg"
    print("-Model Init Start-")
    if not os.path.exists(init_image):
        return

    img = image.load_img(init_image, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    try:
        cropper.crop_objects(init_image)  # yolo
        in_out_model.predict(img_array, verbose=0)
        car_type_model.predict(img_array, verbose=0)
        aggr_model.predict(img_array, verbose=0)
        print("-Model loading Done-")
    except Exception as e:
        print(f"{'*'*25}\n**Model Init Error**\n{e}\n{'*'*25}")

init_Predict()

pred_time_list = []

def img_process(img_path):
        # YOLO에 사용할 이미지를 BGR 형식으로 변환
        temp_img = cv2.imread(img_path)

        # 이미지가 제대로 로드되었는지 확인
        if temp_img is None:
            print(f"Image at path '{img_path}' could not be loaded.")
            return None, None

        yolo_img = copy.copy(temp_img)
        temp_img = cv2.resize(temp_img, (224, 224))
        temp_img = temp_img.astype(np.float32)
        temp_img = np.expand_dims(temp_img, axis=0)
        temp_img /= 255.0

        return temp_img, yolo_img

# 모든 이미지 파일을 가져 오기
def get_image_files(directory):
    return [os.path.join(root, f) for root, dirs, files in os.walk(directory) for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

img_list = get_image_files(dataset_dir)
print(f"{'*'*40}\n\t\t총 {len(img_list)}개 Data test start\n{'*'*40}")

# Acc 통계 초기화
car_type_count = 0
car_type_answer = 0

in_out_count = 0
in_out_answer = 0

aggr_count = 0
aggr_answer = 0

total_count = 0
total_answer = 0

car_type_label = ""
in_out_label = ""
aggr_label = ""

def preprocessing_image(image):
    try:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    except Exception as e:
        print(f"image shape: {image.shape}, {e}")
        return image

    # 2. 히스토그램 평활화 (대비 조정)
    equalized_image = cv2.equalizeHist(gray_image)
    return equalized_image

for img_path in tqdm.tqdm(img_list):
    start = time.time()
    total_count += 1
    processed_img, yolo_img = img_process(img_path)
    if processed_img is None:
        continue

    # temp label_1 == "덤프 X" 일시 입 출차만 검출 예정, 테스트 에서는 미진행
    temp_label_1 = os.path.basename(os.path.dirname(img_path))

    # 차종 검출
    predictions = car_type_model.predict(processed_img, verbose=False)
    predicted_class = np.argmax(predictions, axis=1)
    car_type_result = car_type_labels[predicted_class[0]]

    # 입출차 확인
    inout_pred = in_out_model.predict(processed_img, verbose=False)
    inout_pred_class = np.argmax(inout_pred, axis=1)
    in_out_result = in_out_labels[inout_pred_class[0]]

    if temp_label_1 == "덤프 X" or temp_label_1 == "not_dump":
        # continue
        car_type_label = "not_dump"
        if car_type_result == "not_dump":
            car_type_answer += 1
            total_answer += 1
        else:
            save_path = fr"{os.path.join(wrong_dir, car_type_label)}\pred_{car_type_result}_{total_count}.jpg"
            print(f"{save_path} 이미지를 저장 하였습니다.")
            cv2.imwrite(save_path, yolo_img)

        car_type_count += 1
        in_out_label = ""
        aggr_label = ""
        print(
            f"car type label: {car_type_label}\t pred: {car_type_result} {car_type_label == car_type_result} ({car_type_answer / car_type_count * 100:0.2f}%)\t\tTotal: {total_answer}/{total_count}({total_answer / total_count*100:0.2f}%)")
    # 덤프 일때 temp_1은 골재 종류가 됨
    # 골재 종류 검출
    else:
        aggr_label = temp_label_1
        in_out_label = os.path.basename(os.path.dirname(os.path.dirname(img_path))) # 입출차
        car_type_label = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(img_path)))) # 덤프 O

        # crop
        cropped_objects = cropper.crop_objects(yolo_img)  # yolo
        if cropped_objects is None:
            total_count -= 1
            continue

        # crop data 전처리
        cropped_objects = preprocessing_image(cropped_objects) # gray, hist
        cropped_objects = np.expand_dims(cropped_objects, axis=0)  # 차원 추가
        cropped_objects = np.expand_dims(cropped_objects, axis=-1)  # (1, 224, 224, 1)로 변환
        cropped_objects = np.concatenate([cropped_objects] * 3, axis=-1)  # (1, 224, 224, 3)로 변환
        cropped_objects = cropped_objects.astype(np.float32) # 255나누기 위해
        cropped_objects /= 255.0

        # aggr 검출
        predictions2 = aggr_model.predict(cropped_objects, verbose=False)
        predicted_class2 = np.argmax(predictions2, axis=1)
        aggr_result = aggr_labels[predicted_class2[0]]
        pred_time_list.append(time.time()-start)
        aggr_label = "25mm" if aggr_label == "25mm 골재" else "cover" if aggr_label == "덮개" else "sand" if aggr_label == "부순모래" else "empty" if aggr_label == "비어있음(empty)" else aggr_label
        in_out_label = "in" if in_out_label == "입차" else "out"
        car_type_label = "dump"

        if car_type_label == car_type_result:
            car_type_answer += 1
        else:
            save_path = fr"{os.path.join(wrong_dir, car_type_label)}\pred_{car_type_result}_{total_count}.jpg"
            print(f"{save_path} 이미지를 저장 하였습니다.")
            cv2.imwrite(save_path, yolo_img)

        if aggr_label == aggr_result:
            aggr_answer += 1
        else:
            save_path = fr"{os.path.join(wrong_dir, aggr_label)}\pred_{aggr_result}_{total_count}.jpg"
            print(f"{save_path} 이미지를 저장 하였습니다.")
            cv2.imwrite(save_path, yolo_img)

        if in_out_label == in_out_result:
            in_out_answer += 1
        else:
            save_path = fr"{os.path.join(wrong_dir, in_out_label)}\pred_{in_out_result}_{total_count}.jpg"
            print(f"{save_path} 이미지를 저장 하였습니다.")
            cv2.imwrite(save_path, yolo_img)

        if car_type_label == car_type_result and aggr_label == aggr_result and in_out_label == in_out_result:
            total_answer += 1

        car_type_count += 1
        aggr_count += 1
        in_out_count += 1
        print(f"car type label: {car_type_label}\t pred: {car_type_result} {car_type_label==car_type_result} ({car_type_answer/car_type_count*100:0.2f}%)\t\tin out label: {in_out_label}\t pred: {in_out_result} {in_out_label == in_out_result} ({in_out_answer/in_out_count*100:0.2f}%)\t\taggr label: {aggr_label}\t  pred: {aggr_result} {aggr_label == aggr_result} ({aggr_answer/aggr_count*100:0.2f}%)\t\tTotal: {total_answer}/{total_count}({total_answer/total_count*100:0.2f}%)")

# 하위 폴더가 비어 있는지 확인하고 삭제
for root, dirs, files in os.walk(wrong_dir):
    for dir_name in dirs:
        dir_path = os.path.join(root, dir_name)
        # 폴더가 비어 있는지 확인
        if not os.listdir(dir_path):  # 폴더가 비어 있으면
            shutil.rmtree(dir_path)  # 폴더 삭제

print("비어 있는 폴더가 삭제되었습니다.")
# 최종 결과 출력
print(f"{'*'*40}\nTotal Acc Results (Aver Pred Time: {np.mean(pred_time_list):0.2f}s): \n\t\tCar Type: {car_type_answer}/{car_type_count} ({car_type_answer/car_type_count*100:0.2f}%)\n\t\tIn Out: {in_out_answer}/{in_out_count} ({in_out_answer/in_out_count*100:0.2f}%)\n\t\tAggrgate: {aggr_answer}/{aggr_count} ({aggr_answer/aggr_count*100:0.2f}%)\n\t\tTotal Acc: {total_answer}/{total_count} ({total_answer/total_count*100:0.2f}%)\n{'*'*40}")