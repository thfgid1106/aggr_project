"""
이미지 split 전용
- 입력: 클래스별 하위 폴더를 가진 상위 폴더
- 출력: train/val(/test) 구조로 파일 복사(또는 이동)
- SCHEME 으로 8:2 또는 7:2:1 선택
"""

import os
import shutil
import random
from math import floor
from collections import defaultdict
from tqdm import tqdm

# ==================== 설정 ====================
input_folder_path  = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\crop"
output_folder_path = r"D:\HS\Project\2025\Asia_dump\Code\data\HL\aggr\260303\split"
os.makedirs(output_folder_path, exist_ok=True)

# "8:2" 또는 "7:2:1"
SCHEME = "7:2:1"        # ← 바꿔서 사용 ("8:2" 가능)
SEED = 42                 # 재현성을 위한 시드 (원하면 None)
MOVE_FILES = False        # True면 이동(shutil.move), False면 복사(shutil.copy2)

# 허용 확장자
IMG_EXTS = (".png", ".jpg", ".jpeg")

# ==================== 내부 유틸 ====================
def get_split_map(scheme: str):
    if scheme == "8:2":
        return {"train": 8, "val": 2}
    elif scheme == "7:2:1":
        return {"train": 7, "val": 2, "test": 1}
    else:
        raise ValueError("SCHEME은 '8:2' 또는 '7:2:1'만 가능")

def ensure_dirs(base_out: str, classes, split_map):
    for split in split_map.keys():
        for cls in classes:
            if cls.lower() == "thumbs.db": 
                continue
            os.makedirs(os.path.join(base_out, split, cls), exist_ok=True)

def list_class_dirs(base_in: str):
    return [d for d in os.listdir(base_in) 
            if os.path.isdir(os.path.join(base_in, d)) and d.lower() != "thumbs.db"]

def list_images(folder: str):
    return [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)]

def split_counts(total: int, split_map: dict):
    """
    총 이미지 수(total)를 split_map 비율대로 분배하여 (train,val[,test]) 개수를 반환.
    합이 정확히 total이 되도록 나머지를 앞에서부터 채움.
    """
    denom = sum(split_map.values())
    # 기본은 내림
    base = {k: floor(total * v / denom) for k, v in split_map.items()}
    assigned = sum(base.values())
    remainder = total - assigned
    # 남은 개수는 비율이 큰 split부터(혹은 키 순서) 배분
    # 여기서는 키 순서대로 train->val->test에 할당
    for k in split_map.keys():
        if remainder <= 0:
            break
        base[k] += 1
        remainder -= 1
    return base

def unique_path(dst_path: str) -> str:
    """대상 경로에 동일 파일명이 있으면 _1, _2 ... 붙여 충돌 방지"""
    if not os.path.exists(dst_path):
        return dst_path
    root, ext = os.path.splitext(dst_path)
    i = 1
    while True:
        cand = f"{root}_{i}{ext}"
        if not os.path.exists(cand):
            return cand
        i += 1

def copy_or_move(src: str, dst: str, move: bool = False):
    if move:
        shutil.move(src, dst)
    else:
        shutil.copy2(src, dst)

# ==================== 메인 ====================
def main():
    if SEED is not None:
        random.seed(SEED)

    split_map = get_split_map(SCHEME)
    classes = list_class_dirs(input_folder_path)
    ensure_dirs(output_folder_path, classes, split_map)

    stats = defaultdict(lambda: defaultdict(int))  # stats[class][split] = count

    for cls in classes:
        in_cls = os.path.join(input_folder_path, cls)
        imgs = list_images(in_cls)
        # 셔플
        random.shuffle(imgs)

        # 개수 배분
        counts = split_counts(len(imgs), split_map)
        # 인덱스 범위 계산
        idx = 0
        for split, cnt in counts.items():
            out_dir = os.path.join(output_folder_path, split, cls)
            for _ in range(cnt):
                if idx >= len(imgs):
                    break
                fn = imgs[idx]
                idx += 1
                src = os.path.join(in_cls, fn)
                dst = os.path.join(out_dir, fn)
                dst = unique_path(dst)
                copy_or_move(src, dst, move=MOVE_FILES)
                stats[cls][split] += 1

        # 남는 이미지가 있으면(드물지만) train에 넣어 마무리
        while idx < len(imgs):
            fn = imgs[idx]
            idx += 1
            src = os.path.join(in_cls, fn)
            dst = unique_path(os.path.join(output_folder_path, "train", cls, fn))
            copy_or_move(src, dst, move=MOVE_FILES)
            stats[cls]["train"] += 1

    # 리포트
    print("✅ Split 완료")
    print(f" - SCHEME: {SCHEME} (MOVE_FILES={MOVE_FILES})")
    print(f" - 출력 경로: {output_folder_path}")
    total = 0
    for cls in classes:
        line = [f"[{cls}]"]
        cls_sum = 0
        for split in split_map.keys():
            c = stats[cls].get(split, 0)
            cls_sum += c
            line.append(f"{split}:{c}")
        total += cls_sum
        print("  " + "  ".join(line) + f"  | total:{cls_sum}")
    print(f" - 전체 파일 수: {total}")

if __name__ == "__main__":
    main()
