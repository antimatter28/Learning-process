import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from tqdm import tqdm

# 生成数据
data, labels = make_moons(n_samples=1000, noise=0.1, random_state=42)

class Expert(nn.Module):
    def __init__(self, input_size, output_size): 
        super(Expert, self).__init__()
        self.linear = nn.Linear(input_size, output_size)
        
    def forward(self, data):
        x = self.linear(data)
        return x
 
 
class GatingNetwork(nn.Module):
    def __init__(self, input_size, num_experts):
        super(GatingNetwork, self).__init__()
        self.linear1 = nn.Linear(input_size, 4)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(4, num_experts)
        self.softmax = nn.Softmax(dim=-1)
  
    def forward(self, data): 
        x = self.linear1(data)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.softmax(x)
        return x
 
 
class MixtureOfExperts(nn.Module):
    def __init__(self, num_experts=2):
        super(MixtureOfExperts, self).__init__()  
        self.expert1 = Expert(2, 1)
        self.expert2 = Expert(2, 1)
        self.gating = GatingNetwork(2, num_experts)
        self.sigmoid = nn.Sigmoid()
      
    def forward(self, data):
        expert1_output = self.expert1(data)
        expert2_output = self.expert2(data)  
        
        gating_output = self.gating(data)
 
        s = (expert1_output * gating_output[:, 0].unsqueeze(1) + 
             expert2_output * gating_output[:, 1].unsqueeze(1))
        
        a = self.sigmoid(s)
        
        return a
 
    def backward(self, y_hat, labels, criterion, optimizer): 
        optimizer.zero_grad()
        loss = criterion(y_hat, labels)    
        loss.backward()
        optimizer.step()
        return loss.item()
 
 
# Define the model, loss, and optimizer
moe = MixtureOfExperts()
criterion = nn.BCELoss()  # 使用二元交叉熵损失更适合二分类问题
optimizer = torch.optim.Adam(moe.parameters(), lr=0.01)
 
# Convert data and labels to float tensors
data_tensor = torch.tensor(data).float()
labels_tensor = torch.tensor(labels).view(-1, 1).float()
 
# Training loop
num_epochs = 500 
losses = []
for epoch in tqdm(range(num_epochs)):
    # Forward pass
    y_hat = moe.forward(data_tensor)
 
    # Backward pass and optimization
    loss_value = moe.backward(y_hat, labels_tensor, criterion, optimizer)
    losses.append(loss_value)
 
# 绘制损失曲线
plt.figure(figsize=(10, 5))
plt.plot(losses)
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

# 获取专家和门控网络的参数
expert1_weights = moe.expert1.linear.weight.detach().numpy()
expert2_weights = moe.expert2.linear.weight.detach().numpy()
 
expert1_bias = moe.expert1.linear.bias.detach().numpy()
expert2_bias = moe.expert2.linear.bias.detach().numpy()
 
gating_weights = moe.gating.linear2.weight.detach().numpy()
 
# 绘制决策边界
x_min, x_max = data[:, 0].min() - 0.5, data[:, 0].max() + 0.5
y_min, y_max = data[:, 1].min() - 0.5, data[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                     np.linspace(y_min, y_max, 100))

# 预测整个网格
Z = moe.forward(torch.tensor(np.c_[xx.ravel(), yy.ravel()]).float())
Z = Z.detach().numpy().reshape(xx.shape) > 0.5

# 绘制决策边界和数据点
plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
class_0 = data[labels == 0]
class_1 = data[labels == 1]
plt.scatter(class_0[:, 0], class_0[:, 1], label='Class 0', alpha=0.5)
plt.scatter(class_1[:, 0], class_1[:, 1], label='Class 1', alpha=0.5)

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.grid(True, c='gray')
plt.legend()
plt.autoscale()
plt.title('Mixture of Experts Decision Boundary')
plt.show()