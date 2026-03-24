import os
'''
yolo 라벨을 다른 라벨로 변경 시 사용
'''
def update_labels_to_zero(labels_dir):
    # labels_dir 안의 모든 .txt 파일을 순회
    for filename in os.listdir(labels_dir):
        if filename.endswith('.txt'):
            file_path = os.path.join(labels_dir, filename)
            with open(file_path, 'r') as file:
                lines = file.readlines() # file에 있는 내용을 한 줄씩 읽음

            # 모든 클래스 정보를 0으로 변경
            updated_lines = []                                                                                                                                                                                                                                                                                                                                                   
            for line in lines:
                parts = line.split() # line을 공백 기준으로 분리
                if len(parts) > 0:
                    new_line = '0 ' + ' '.join(parts[1:]) + '\n'  # 클래스 0으로 변경, ex) ['2', '0.45', '0.55', '0.30', '0.40'] → '0 ' + "0.45 0.55 0.30 0.40" + '\n' → ['0', '0.45', '0.55', '0.30', '0.40']
                    updated_lines.append(new_line)

            # 변경된 내용을 파일에 저장
            with open(file_path, 'w') as file:
                file.writelines(updated_lines)

# 사용 예
labels_directory = r'E:\aggregate\datasets\aggregate_type_datasets\test\labels'  # labels 디렉토리 경로
update_labels_to_zero(labels_directory)