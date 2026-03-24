import tensorflow as tf

# .h5 모델 경로
h5_model_path = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\aggr\250520\best_20250520_aggr.h5"

# 저장할 SavedModel 폴더 경로
saved_model_path = r"D:\HS\Project\2025\Asia_dump\Code\train_outputs\aggr\250520"

# 모델 불러오기
model = tf.keras.models.load_model(h5_model_path)

# SavedModel 포맷으로 저장
model.save(saved_model_path + '.keras')


print("모델이 SavedModel 포맷으로 저장되었습니다:", saved_model_path)
