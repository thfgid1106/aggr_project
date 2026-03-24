# import json

# # 수정할 json파일 불러오기
# with open("C:/Users/SHLab/Desktop/HS/Project/2024/clinker/clinker/dataset/train3/jin.json", "r") as file:
#     dic = json.load(file)

# # 설정값

# # 변경 할 images의 id 시작 값
# images_id = 16
# # 변경 할 annotations의 id 시작 값
# annotations_id = 710
# # 변경 할 annotations의 image_id의 마지막 값
# annotations_image_id = 30
# # json안의 총 이미지 수
# image_total_num = 15


# def modify_json(dic, images_id, annotations_id, annotations_image_id, image_total_num):
#     # annotations 에 id 값 바꾸는 코드
#     for i in range(len(dic["annotations"])):
#         dic["annotations"][i]["id"] = annotations_id
#         annotations_id += 1

#     # images의 id 변경
#     for i in range(len(dic["images"])):
#         dic["images"][i]["id"] = images_id
#         images_id += 1

#     # annotations에 image_id 변경
#     for i in range(image_total_num, 0, -1):
#         for j in dic["annotations"]:
#             if j["image_id"] == i:
#                 j["image_id"] = annotations_image_id
#         annotations_image_id -= 1

#     # 필요없는 데이터 삭제
#     # for i in range(len(dic)):
#     #     del dic["images"][i]["flickr_url"]
#     #     del dic["images"][i]["coco_url"]
    
#     return dic

# modify_json(dic, images_id, annotations_id, annotations_image_id, image_total_num)

# with open("modify_json.json", "w") as file:
#     json.dump(dic, file, ensure_ascii=False, indent=4)



import json

# 수정할 json파일 불러오기
with open("C:/Users/SHLab/Desktop/HS/Project/2024/clinker/clinker/dataset/label5/train5(220)_coco.json", "r") as file:
    dic = json.load(file)

def modify_json(dic):
    # images의 ID 개수만큼 데이터 삭제
    num_images = len(dic["images"])
    
    for i in range(num_images):
        if "flickr_url" in dic["images"][i]:
            del dic["images"][i]["flickr_url"]
        if "coco_url" in dic["images"][i]:
            del dic["images"][i]["coco_url"]
    
    return dic

modify_json(dic)
with open("train5(220)_coco.json", "w") as file:
    json.dump(dic, file, ensure_ascii=False, indent=4)
