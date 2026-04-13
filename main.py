import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import time

from MLP_5L import MLP_5L
from MLP_20L import MLP_20L, MLP_4x5L_Residual
from MLP_40L import MLP_40L, MLP_8x5L_Residual, MLP_4x10L_Residual


# record training and testinng info
info = {}

# set hyper parameters
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
model = MLP_20L(hidden_feature=1024).to(device)
print(model.parameters)
epoch = 50
batch_size = 64
lr = 0.01
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

info.update({
    'model': model.name,
    'optimzer': 'Adam',
    'loss function': 'CrossEntropy Loss',
    'learning rate': lr,
    'beta1': 0.9,
    'beta2': 0.999,
    'epoch': epoch
})

# load data and preprocess 
trans = transforms.Compose([
    transforms.ToTensor(),
])
train_datasets = datasets.MNIST(root="./MNIST/train", train=True, download=True, transform=trans)
test_datasets = datasets.MNIST(root="./MNIST/test", train=False, download=True, transform=trans)
train_loader = DataLoader(train_datasets, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_datasets, batch_size=batch_size, shuffle=False)

# train
ave_train_time = 0
ave_test_time = 0
for i in range(epoch):
    start_time = time.time()
    train_loss_sum = 0.0
    train_num_sample = 0
    train_accurate = 0
    
    test_loss_sum = 0.0
    test_num_sample = 0
    test_accurate = 0
    
    model.train()
    for X, y in train_loader:
        X = X.to(device)
        y = y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)
        
        optimizer.zero_grad()        
        loss.backward()
        optimizer.step()
        
        train_loss_sum += loss.item()
        train_num_sample += X.shape[0]
        train_accurate += (pred.argmax(dim=1) == y).sum().item()
    
    end_time1 = time.time()
    
    f = "epoch{epoch:<3}: train-  loss  {loss:.3f},   accuracy  {accuracy:.3f},  time  {time:.2f}s"
    print(f.format(epoch=i, loss=train_loss_sum/train_num_sample*batch_size, accuracy=train_accurate/train_num_sample, time=end_time1-start_time))
    

    
    # test
    model.eval()
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            y = y.to(device)
            pred = model(X)
            loss = loss_fn(pred, y)
            
            test_loss_sum += loss.item()
            test_num_sample += X.shape[0]
            test_accurate += (pred.argmax(dim=1) == y).sum().item()
        end_time2 = time.time()
            
        f = "          test -  loss  {loss:.3f},   accuracy  {accuracy:.3f},  time  {time:.2f}s"
        print(f.format(loss=test_loss_sum/test_num_sample*batch_size, accuracy=test_accurate/test_num_sample, time=end_time2-end_time1))   
        
    
    ave_train_time += end_time1 - start_time
    ave_test_time += end_time2 - end_time1
    
    info.update({f'epoch{i+1}': {
        'train loss': train_loss_sum/train_num_sample*batch_size,
        'train accuracy': train_accurate/train_num_sample,
        'test loss': test_loss_sum/test_num_sample*batch_size,
        'test accuracy': test_accurate/test_num_sample,
    }}) 


info.update({'training time per epoch': ave_train_time / epoch, 'testing time per epoch':ave_test_time/epoch})

# import json 
# with open(f'./results{model.name}_res.json', 'w') as f:
#     json.dump(info, f)
