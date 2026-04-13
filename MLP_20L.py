from utils import *
from torch import nn

class ResidualBlock_5L(nn.Module):
    def __init__(self, input_feature, output_feature, hidden_feature):
        super().__init__()
        
        self.mlp = nn.Sequential(
            MyLinear(input_feature, hidden_feature),
            MyBatchNorm1d(hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, hidden_feature),       
            MyBatchNorm1d(hidden_feature),
            MyReLU(), 
            MyLinear(hidden_feature, hidden_feature),       
            MyBatchNorm1d(hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, hidden_feature),       
            MyBatchNorm1d(hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, output_feature),
            MyBatchNorm1d(output_feature)
        )
        
        self.residual = nn.Sequential(
            MyLinear(input_feature, hidden_feature),       
            MyBatchNorm1d(hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, output_feature),
            MyBatchNorm1d(output_feature)   
        )
        
    def forward(self, input):
        return self.mlp(input) + self.residual(input)
    
    

class MLP_20L(nn.Module):
    def __init__(self, input_feature=784, output_feature=10, hidden_feature=1024):
        super().__init__()
        
        self.name = 'MLP_20L'
        self.flatten = nn.Flatten()
        self.mlp = nn.ModuleList([
            MyLinear(input_feature, hidden_feature),
            MyBatchNorm1d(hidden_feature),
            nn.ReLU()
        ])
        for i in range(19):
            self.mlp.append(nn.Sequential(
                MyLinear(hidden_feature, hidden_feature),
                MyBatchNorm1d(hidden_feature),
                nn.ReLU()
            ))
        self.mlp.append(MyLinear(hidden_feature, output_feature))
        self.classify = nn.Softmax(dim=1)
        
        
    def forward(self, input):
        X = self.flatten(input)
        for layer in self.mlp:
            X = layer(X)
        logits = self.classify(X)    
        return logits
    
    
class MLP_4x5L_Residual(nn.Module):
    def __init__(self, input_feature=784, output_feature=10, hidden_feature=1024):
        super().__init__()
        
        self.name = 'MLP_4x5L_Residual'
        self.flatten = nn.Flatten()
        
        self.mlp = nn.Sequential(
            ResidualBlock_5L(input_feature, hidden_feature, hidden_feature),
            MyReLU(),
            ResidualBlock_5L(hidden_feature, hidden_feature, hidden_feature),
            MyReLU(),
            ResidualBlock_5L(hidden_feature, hidden_feature, hidden_feature),
            MyReLU(),
            ResidualBlock_5L(hidden_feature, hidden_feature, hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, output_feature)
        )
        self.classify = nn.Softmax(dim=1)
        
    def forward(self, input):
        X = self.flatten(input)
        X = self.mlp(X)
        logits = self.classify(X)
        return logits