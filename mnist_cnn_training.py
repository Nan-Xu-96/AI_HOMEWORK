#!/usr/bin/env python3
"""
MNIST 手写数字识别 - CNN 训练脚本
读取原始二进制格式 (idx3-ubyte / idx1-ubyte) 的 MNIST 数据集
"""

import struct
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os


# ============================================================
# 1. 读取 MNIST 二进制文件
# ============================================================

def read_idx(filename):
    with open(filename, 'rb') as f:
        magic = struct.unpack(">I", f.read(4))[0] # upack是变成整数
        type_code = (magic >> 8) & 0xFF# 去掉最后一个字节就是数据类型
        ndim = magic & 0xFF#最后一个字节是维度
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    
    data = data.reshape(shape)
    return data


def load_mnist(data_dir='./'):
    """加载 MNIST 数据集"""
    train_images = read_idx(os.path.join(data_dir, 'train-images-idx3-ubyte'))   # (60000, 28, 28)
    train_labels = read_idx(os.path.join(data_dir, 'train-labels-idx1-ubyte'))   # (60000,)
    test_images = read_idx(os.path.join(data_dir, 't10k-images-idx3-ubyte'))     # (10000, 28, 28)
    test_labels = read_idx(os.path.join(data_dir, 't10k-labels-idx1-ubyte'))     # (10000,)
    
    # 归一化到 [0, 1]
    train_images = train_images.astype(np.float32) / 255.0
    test_images = test_images.astype(np.float32) / 255.0
    
    # 增加通道维度 (N, 1, 28, 28)，因为torch的卷积层需要输入为 (N, C, H, W)，这个由于是灰度图所以只有一个channel
    train_images = train_images[:, np.newaxis, :, :]
    test_images = test_images[:, np.newaxis, :, :]
    
    return train_images, train_labels, test_images, test_labels


# ============================================================
# 2. 定义 Dataset
# ============================================================

class MNISTDataset(Dataset):
    def __init__(self, images, labels):
        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)# 这个是分类的时候的交叉熵损失，torch的要求
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


# ============================================================
# 3. 定义 CNN 模型
# ============================================================

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)# 提取32个特征，根据28+2X2-5+1=28，所以输入和输出维度不变
        self.pool = nn.MaxPool2d(2, 2)# 高宽减半 14*14
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)#本质就是flatten操作
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)#本质就是flatten操作
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ============================================================
# 4. 训练和评估
# ============================================================

def train(model, train_loader, criterion, optimizer, device):#需要优化器以及损失函数
    model.train()# 现在是训练模式
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()#先把梯度赋值为零
        outputs = model(images)
        loss = criterion(outputs, labels)# 由于内部会自己做softmax，所以不需要再做softmax，而且默认返回的是所有样本的平均loss
        loss.backward()
        optimizer.step()# 梯度下降
        
        total_loss += loss.item() * images.size(0)
        predicted = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device):# 评估的时候就不需要优化器了
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():# 关闭梯度追踪
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# ============================================================
# 5. 主程序
# ============================================================

if __name__ == '__main__':
    # 参数配置
    DATA_DIR = '.'  # 当前目录
    BATCH_SIZE = 128
    EPOCHS = 10
    LR = 0.01
    WEIGHT_DECAY = 1e-4
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    train_images, train_labels, test_images, test_labels = load_mnist(DATA_DIR)
    print(f"训练集: {train_images.shape}, 测试集: {test_images.shape}")
    
    # 创建 Dataset 和 DataLoader
    train_dataset = MNISTDataset(train_images, train_labels)
    test_dataset = MNISTDataset(test_images, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 创建模型
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    print("\n开始训练...")
    print("-" * 50)
    
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        print(f"Epoch {epoch}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
    
    print("-" * 50)
    print(f"训练完成！最终测试准确率: {test_acc:.2f}%")
