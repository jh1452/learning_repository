import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import time

def mlp_5L(in_dim, out_dim, mid_dim):
    return nn.Sequential(
        nn.Linear(in_dim, mid_dim),
        nn.BatchNorm1d(num_features=mid_dim),
        nn.ReLU(),
        nn.Linear(mid_dim, mid_dim),
        nn.BatchNorm1d(num_features=mid_dim),
        nn.ReLU(),
        nn.Linear(mid_dim, mid_dim),
        nn.BatchNorm1d(num_features=mid_dim),
        nn.ReLU(),
        nn.Linear(mid_dim, mid_dim),
        nn.BatchNorm1d(num_features=mid_dim),
        nn.ReLU(),
        nn.Linear(mid_dim, out_dim),
    )


class Residual_10L(nn.Module):
    def __init__(self, in_dim, out_dim, mid_dim):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Linear(in_features=in_dim, out_features=1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.mlp = nn.Sequential(
            mlp_5L(in_dim, mid_dim, mid_dim),
            nn.BatchNorm1d(mid_dim),
            nn.ReLU(),
            
            mlp_5L(mid_dim, out_dim, mid_dim),
            nn.BatchNorm1d(out_dim)
        )
    
    def forward(self, input):
        X = self.mlp(input)
        resi = self.residual(input)
        return X + resi
    
    
class Residual_5L(nn.Module):
    def __init__(self, in_dim, out_dim, mid_dim):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Linear(in_features=in_dim, out_features=1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.mlp = nn.Sequential(
            mlp_5L(in_dim, out_dim=out_dim, mid_dim=mid_dim),
            nn.BatchNorm1d(out_dim),
        )
    
    def forward(self, input):
        X = self.mlp(input)
        resi = self.residual(input)
        return X + resi
    
        

class MLP_Offical_5L(nn.Module):
    def __init__(self, in_dim=784, out_dim=10):
        super().__init__()
        
        self.flatten = nn.Flatten(start_dim=1)
        self.mlp = nn.Sequential(
            nn.BatchNorm1d(num_features=784),
            nn.Linear(in_dim, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(num_features=1024),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(num_features=1024),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(num_features=1024),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(num_features=1024),
            nn.Linear(1024, out_dim)
        )
        self.classify = nn.Softmax(dim=1)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        
    def forward(self, input):
        X = self.flatten(input)
        logits = self.classify(self.mlp(X))
        return logits
    

class MLP_Offical_20L(nn.Module):
    def __init__(self, in_dim=784, out_dim=10):
        super().__init__()
        
        self.flatten = nn.Flatten(start_dim=1)
        self.mlp = nn.Sequential(
            mlp_5L(in_dim=in_dim, out_dim=256, mid_dim=256),
            nn.BatchNorm1d(num_features=256),
            nn.ReLU(),
            
            mlp_5L(in_dim=256, out_dim=512, mid_dim=512),
            nn.BatchNorm1d(num_features=512),
            nn.ReLU(),
            
            mlp_5L(in_dim=512, out_dim=512, mid_dim=512),
            nn.BatchNorm1d(num_features=512),
            nn.ReLU(),
            
            mlp_5L(in_dim=512, out_dim=out_dim, mid_dim=1024),
        )
        self.classify = nn.Softmax(dim=1)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        
    def forward(self, input):
        X = self.flatten(input)
        logits = self.classify(self.mlp(X))
        return logits
    

class MLP_Offical_20L_Residual(nn.Module):
    def __init__(self, in_dim=784, out_dim=10):
        super().__init__()
        
        self.flatten = nn.Flatten(start_dim=1)
        self.mlp = nn.Sequential(
            Residual_10L(in_dim=in_dim, out_dim=1024, mid_dim=1024),
            Residual_10L(in_dim=1024, out_dim=out_dim, mid_dim=1024),
        )
        self.classify = nn.Softmax(dim=1)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        
    def forward(self, input):
        X = self.flatten(input)
        logits = self.classify(self.mlp(X))
        return logits
    

class MLP_Offical_40L(nn.Module):
    def __init__(self, in_dim=784, out_dim=10):
        super().__init__()
        
        self.flatten = nn.Flatten(start_dim=1)
        self.mlp = nn.Sequential(
            mlp_5L(in_dim=in_dim, out_dim=256, mid_dim=256),
            nn.BatchNorm1d(num_features=256),
            nn.ReLU(),
            
            mlp_5L(in_dim=256, out_dim=512, mid_dim=512),
            nn.BatchNorm1d(num_features=512),
            nn.ReLU(),    

            mlp_5L(in_dim=512, out_dim=512, mid_dim=512),
            nn.BatchNorm1d(num_features=512),
            nn.ReLU(),
            
            mlp_5L(in_dim=512, out_dim=1024, mid_dim=512),
            nn.BatchNorm1d(num_features=1024),
            nn.ReLU(),
            
            mlp_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.BatchNorm1d(num_features=1024),
            nn.ReLU(),

            mlp_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.BatchNorm1d(num_features=1024),
            nn.ReLU(),
            
            mlp_5L(in_dim=1024, out_dim=512, mid_dim=1024),
            nn.BatchNorm1d(num_features=512),
            nn.ReLU(),
            
            mlp_5L(in_dim=512, out_dim=out_dim, mid_dim=512),
        )
        self.classify = nn.Softmax(dim=1)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        
    def forward(self, input):
        X = self.flatten(input)
        logits = self.classify(self.mlp(X))
        return logits
    
    
    
class MLP_Offical_40L_Residual(nn.Module):
    def __init__(self, in_dim=784, out_dim=10):
        super().__init__()
        
        self.flatten = nn.Flatten(start_dim=1)
        self.mlp = nn.Sequential(
            Residual_10L(in_dim=in_dim, out_dim=1024, mid_dim=1024),
            Residual_10L(in_dim=1024, out_dim=1024, mid_dim=1024),
            Residual_10L(in_dim=1024, out_dim=1024, mid_dim=1024),
            Residual_10L(in_dim=1024, out_dim=out_dim, mid_dim=1024),
        )
        self.classify = nn.Softmax(dim=1)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        
    def forward(self, input):
        X = self.flatten(input)
        logits = self.classify(self.mlp(X))
        return logits
    
class MLP_Offical_5x8L_Residual(nn.Module):
    def __init__(self, in_dim=784, out_dim=10):
        super().__init__()
        
        self.flatten = nn.Flatten(start_dim=1)
        self.mlp = nn.Sequential(
            Residual_5L(in_dim=in_dim, out_dim=1024, mid_dim=1024),
            nn.ReLU(),
            Residual_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.ReLU(),
            Residual_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.ReLU(),
            Residual_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.ReLU(),
            Residual_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.ReLU(),
            Residual_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.ReLU(),
            Residual_5L(in_dim=1024, out_dim=1024, mid_dim=1024),
            nn.ReLU(),
            mlp_5L(in_dim=1024, out_dim=out_dim, mid_dim=1024)
        )
        self.classify = nn.Softmax(dim=1)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        
    def forward(self, input):
        X = self.flatten(input)
        logits = self.classify(self.mlp(X))
        return logits


