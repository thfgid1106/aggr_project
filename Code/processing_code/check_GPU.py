# # CUDA 사용 가능 여부 확인
# import torch
# if torch.cuda.is_available():
#     print("사용 가능")
#     print(f"사용할 수 있는 GPU 장치 수: {torch.cuda.device_count()}")
#     print(f"현재 사용 GPU 이름: {torch.cuda.get_device_name(torch.cuda.current_device())}")
# else:
#     print("불가능")

# # import os
# # os.environ['KMP_DUPLICATE_LIB_OK']='True'

#tf gpu 설치 확인
# import tensorflow as tf
# print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))
# print(tf.config.list_physical_devices('GPU'))
# print(tf.__version__)

# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     print("✅ GPU 사용 가능:", gpus)
# else:
#     print("❌ GPU를 사용할 수 없습니다.")


# # 파이토치 설치 확인
# import torch
# print(f"get device name : {torch.cuda.get_device_name(0)}")
# print(f"is available : {torch.cuda.is_available()}")
# print(f"torch version : {torch.__version__}")

# import h5py
# print(h5py.__version__)

#cudnn 버전 확인
import torch
print(torch.backends.cudnn.version())