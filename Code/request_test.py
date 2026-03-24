import requests

url = 'http://127.0.0.1:8000/dmpclsf'
# img_path = r"C:\Users\HelloWorld\Desktop\아세아오인식\241120오인식\모래.jpg"
img_path = r"test_image/img_1.png"
files = {'file2': open(img_path, 'rb')}  # 테스트할 이미지 경로


response = requests.post(url, files=files)
print(response.text)  # 예측 결과 출력
