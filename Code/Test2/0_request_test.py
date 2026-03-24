import requests

url = 'http://127.0.0.1:8000/dmpclsf'
# files = {'file2': open("model/init_image.jpg", 'rb')}  # 테스트할 이미지 경로
# img_path = r"C:\Users\HelloWorld\Desktop\아세아 덤프 구분\덤프 O\25mm 골재\20240913101945_006가9353_CAM_2.jpg"
img_path = r"img_6.png"
files = {'file2': open(img_path, 'rb')}  # 테스트할 이미지 경로

response = requests.post(url, files=files)
print(response.text)  # 예측 결과 출력
