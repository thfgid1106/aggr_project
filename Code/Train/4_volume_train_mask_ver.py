'''
원본 이미지 + empty 영역의 마스크 이미지 추가한 버전

        root_dir: train/val/test 각각의 루트 디렉토리
        예: root_dir/
                ├── 90under/
                │    ├── img001.jpg
                │    ├── img001_mask.png
                └── 90over/
                     ├── img002.jpg
                     ├── img002_mask.png
'''
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm

# ======================== Dataset 구성 ========================
class AggregateDataset(Dataset):
    def __init__(self, root_dir, transform_img=None, transform_mask=None):
        self.samples = []
        self.transform_img = transform_img
        self.transform_mask = transform_mask

        for class_name in ['90under', '90over']:
            class_dir = os.path.join(root_dir, class_name)
            for fname in os.listdir(class_dir):
                if fname.endswith('.jpg'):
                    img_path = os.path.join(class_dir, fname)
                    mask_path = img_path.replace('.jpg', '_mask.png')
                    if not os.path.exists(mask_path):
                        continue
                    self.samples.append((img_path, mask_path, 0 if class_name == '90under' else 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path, label = self.samples[idx]

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        if self.transform_img:
            img = self.transform_img(img)
        if self.transform_mask:
            mask = self.transform_mask(mask)

        # img: [3, H, W], mask: [1, H, W]
        # 채널 차원 concat
        return torch.cat([img, mask], dim=0), label

# ======================== Transform 설정 ========================
transform_img = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

transform_mask = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # [0,1], Normalize 없음!
])

# ======================== 모델 정의 ========================
class VGGWithMask(nn.Module):
    def __init__(self, num_classes=2):
        super(VGGWithMask, self).__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = vgg.features

        # 첫 conv layer 입력 채널 수 수정 (3 -> 4)
        self.features[0] = nn.Conv2d(4, 64, kernel_size=3, padding=1)

        self.avgpool = vgg.avgpool
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


if __name__ == '__main__':
    # ======================== 데이터 로더 ========================
    train_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\volume(empty_masked)\train'
    val_dir = r'D:\HS\Project\2025\Asia_dump\Code\data\volume(empty_masked)\valid'

    train_dataset = AggregateDataset(train_dir, transform_img=transform_img, transform_mask=transform_mask)
    val_dataset = AggregateDataset(val_dir, transform_img=transform_img, transform_mask=transform_mask)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

    # ======================== 학습 설정 ========================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = VGGWithMask(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    best_val_acc = 0.0
    epochs = 100

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0

        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = correct / len(train_dataset)
        print(f"Train Loss: {running_loss:.4f}, Train Acc: {train_acc:.4f}")

        # Validation
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_correct += (outputs.argmax(1) == labels).sum().item()

        val_acc = val_correct / len(val_dataset)
        print(f"Val Acc: {val_acc:.4f}")

        # 모델 저장
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_vgg_with_mask.pth")
            print("✅ 모델 저장 완료 (best_vgg_with_mask.pth)")