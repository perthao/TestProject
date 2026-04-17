import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# Device configuration
#device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


device = torch.device('cpu')
# Hyper-parameters


## You cannot change the parameters inside the CNN ##

# 3x3 convolution
def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=stride, padding=1, bias=False)


# Residual block
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


# ResNet
class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super(ResNet, self).__init__()
        self.in_channels = 16
        self.conv = conv3x3(3, 16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self.make_layer(block, 16, layers[0])
        self.layer2 = self.make_layer(block, 32, layers[1], 2)
        self.layer3 = self.make_layer(block, 64, layers[2], 2)
        self.avg_pool = nn.AvgPool2d(8)
        self.fc = nn.Linear(64, num_classes)

    def make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if (stride != 1) or (self.in_channels != out_channels):
            downsample = nn.Sequential(
                conv3x3(self.in_channels, out_channels, stride=stride),
                nn.BatchNorm2d(out_channels))
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        for i in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        out = self.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


#####################################################################################
########################## You cannot check what's below ############################

num_epochs = 15  # this cannot change!
model = ResNet(ResidualBlock, [1, 1, 1]).to(device)

########################## You cannot check what's above ############################
#####################################################################################
# 训练集：转换为 Tensor 后进行归一化
transform = transforms.Compose([
    transforms.Pad(4),  # 四周填充 4 像素
    transforms.RandomHorizontalFlip(),  # 50% 概率水平翻转
    transforms.RandomCrop(32),  # 随机裁剪回 32x32
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# 测试集：必须使用相同的归一化参数
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# CIFAR-10 dataset
train_dataset = torchvision.datasets.CIFAR10(root='./data',
                                             train=True,
                                             transform=transform,  # 已更新
                                             download=True)

test_dataset = torchvision.datasets.CIFAR10(root='./data',
                                            train=False,
                                            transform=test_transform)  # 替换为 test_transform

# Data loader
train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=100,
                                           shuffle=True)

test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                          batch_size=100,
                                          shuffle=False)
# Loss and optimizer
learning_rate = 0.01
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# 修改优化器参数
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

# 增加余弦退火调度器
# T_max 对应总轮数
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.1,
    steps_per_epoch=len(train_loader),
    epochs=num_epochs,
    pct_start=0.3 # 前 30% 步数升温，后 70% 步数冷却
)

# 引入标签平滑，设置平滑因子为 0.1
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)


# Train the model
total_step = len(train_loader)
curr_lr = learning_rate
for epoch in range(num_epochs):

    model.train()
    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()  # 将这一行放在这里（每步更新）

        if (i + 1) % 100 == 0:
            print("Epoch [{}/{}], Step [{}/{}] Loss: {:.4f}"
                  .format(epoch + 1, num_epochs, i + 1, total_step, loss.item()))
    # Test the model
    model.eval()

    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        print('Accuracy of the model on the test images: {} %/n'.format(100 * correct / total))

# Save the model checkpoint
torch.save(model.state_dict(), 'resnet.ckpt')



"""
D:\anaconda3\envs\pltEnv\python.exe D:\project\PltProject\CNN_CIFAR10.py 
Files already downloaded and verified 
Files already downloaded and verified
Epoch [1/15], Step [100/500] Loss: 2.0057
Epoch [1/15], Step [200/500] Loss: 1.9763
Epoch [1/15], Step [300/500] Loss: 1.8513
Epoch [1/15], Step [400/500] Loss: 1.7915
Epoch [1/15], Step [500/500] Loss: 1.7510
Accuracy of the model on the test images: 24.11 %

Epoch [2/15], Step [100/500] Loss: 1.7090
Epoch [2/15], Step [200/500] Loss: 1.7025
Epoch [2/15], Step [300/500] Loss: 1.6558
Epoch [2/15], Step [400/500] Loss: 1.5892
Epoch [2/15], Step [500/500] Loss: 1.6128
Accuracy of the model on the test images: 30.59 %

Epoch [3/15], Step [100/500] Loss: 1.6968
Epoch [3/15], Step [200/500] Loss: 1.6190
Epoch [3/15], Step [300/500] Loss: 1.4746
Epoch [3/15], Step [400/500] Loss: 1.4324
Epoch [3/15], Step [500/500] Loss: 1.4209
Accuracy of the model on the test images: 34.18 %

Epoch [4/15], Step [100/500] Loss: 1.5269
Epoch [4/15], Step [200/500] Loss: 1.4201
Epoch [4/15], Step [300/500] Loss: 1.3707
Epoch [4/15], Step [400/500] Loss: 1.4197
Epoch [4/15], Step [500/500] Loss: 1.3545
Accuracy of the model on the test images: 48.01 %

Epoch [5/15], Step [100/500] Loss: 1.2441
Epoch [5/15], Step [200/500] Loss: 1.3038
Epoch [5/15], Step [300/500] Loss: 1.3325
Epoch [5/15], Step [400/500] Loss: 1.2393
Epoch [5/15], Step [500/500] Loss: 1.3040
Accuracy of the model on the test images: 51.39 %

Epoch [6/15], Step [100/500] Loss: 1.3400
Epoch [6/15], Step [200/500] Loss: 1.2592
Epoch [6/15], Step [300/500] Loss: 1.2340
Epoch [6/15], Step [400/500] Loss: 1.2758
Epoch [6/15], Step [500/500] Loss: 1.1998
Accuracy of the model on the test images: 60.89 %

Epoch [7/15], Step [100/500] Loss: 1.1902
Epoch [7/15], Step [200/500] Loss: 1.1224
Epoch [7/15], Step [300/500] Loss: 1.1862
Epoch [7/15], Step [400/500] Loss: 1.1487
Epoch [7/15], Step [500/500] Loss: 1.0535
Accuracy of the model on the test images: 60.37 %

Epoch [8/15], Step [100/500] Loss: 1.2394
Epoch [8/15], Step [200/500] Loss: 1.2757
Epoch [8/15], Step [300/500] Loss: 1.1569
Epoch [8/15], Step [400/500] Loss: 1.2250
Epoch [8/15], Step [500/500] Loss: 1.1538
Accuracy of the model on the test images: 68.40 %

Epoch [9/15], Step [100/500] Loss: 1.1293
Epoch [9/15], Step [200/500] Loss: 1.0160
Epoch [9/15], Step [300/500] Loss: 1.1084
Epoch [9/15], Step [400/500] Loss: 1.1238
Epoch [9/15], Step [500/500] Loss: 1.0623
Accuracy of the model on the test images: 75.44 %

Epoch [10/15], Step [100/500] Loss: 1.1273
Epoch [10/15], Step [200/500] Loss: 1.0135
Epoch [10/15], Step [300/500] Loss: 1.0197
Epoch [10/15], Step [400/500] Loss: 1.1510
Epoch [10/15], Step [500/500] Loss: 0.9707
Accuracy of the model on the test images: 74.22 %

Epoch [11/15], Step [100/500] Loss: 1.0320
Epoch [11/15], Step [200/500] Loss: 0.9162
Epoch [11/15], Step [300/500] Loss: 1.0188
Epoch [11/15], Step [400/500] Loss: 1.0434
Epoch [11/15], Step [500/500] Loss: 1.0018
Accuracy of the model on the test images: 78.25 %

Epoch [12/15], Step [100/500] Loss: 1.0042
Epoch [12/15], Step [200/500] Loss: 0.9889
Epoch [12/15], Step [300/500] Loss: 0.9718
Epoch [12/15], Step [400/500] Loss: 0.8737
Epoch [12/15], Step [500/500] Loss: 1.0247
Accuracy of the model on the test images: 79.78 %

Epoch [13/15], Step [100/500] Loss: 0.8781
Epoch [13/15], Step [200/500] Loss: 0.8526
Epoch [13/15], Step [300/500] Loss: 1.0032
Epoch [13/15], Step [400/500] Loss: 0.9706
Epoch [13/15], Step [500/500] Loss: 0.7958
Accuracy of the model on the test images: 80.26 %

Epoch [14/15], Step [100/500] Loss: 0.9258
Epoch [14/15], Step [200/500] Loss: 0.9276
Epoch [14/15], Step [300/500] Loss: 0.9368
Epoch [14/15], Step [400/500] Loss: 0.9687
Epoch [14/15], Step [500/500] Loss: 0.9691
Accuracy of the model on the test images: 81.79 %

Epoch [15/15], Step [100/500] Loss: 0.9457
Epoch [15/15], Step [200/500] Loss: 0.9182
Epoch [15/15], Step [300/500] Loss: 0.8544
Epoch [15/15], Step [400/500] Loss: 0.8971
Epoch [15/15], Step [500/500] Loss: 0.9342
Accuracy of the model on the test images: 82.34 %


进程已结束，退出代码为 0

1.深度数据增强与归一化 (Data Augmentation & Normalization)
引入了 Pad(4)（四周填充）、RandomCrop(32)（随机裁剪）和 RandomHorizontalFlip()（随机水平翻转），并加入了 Normalize（全局归一化）

2.带有权重衰减的 SGD 优化器 (SGD with Momentum & Weight Decay)
换成了 SGD，设置了较大的学习率 0.1、动量 momentum=0.9，并加入了权重衰减 weight_decay=5e-4

3.OneCycleLR 单周期学习率调度器 (Super-Convergence Strategy)
新代码： 引入了非常先进的 OneCycleLR 调度器。

4.标签平滑 (Label Smoothing)
改为了 CrossEntropyLoss(label_smoothing=0.1)。
"""