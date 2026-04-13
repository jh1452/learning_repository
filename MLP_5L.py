from utils import *
from torch import nn

class MLP_5L(nn.Module):
    def __init__(self, input_feature=784, output_feature=10, hidden_feature=1024):
        super().__init__()
        
        self.name = 'MLP_5L'
        self.flatten = nn.Flatten()        
        self.mlp = nn.Sequential(
            MyLinear(input_feature, hidden_feature),
            # MyBatchNorm1d(hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, hidden_feature),   
            # MyBatchNorm1d(hidden_feature),  
            MyReLU(), 
            MyLinear(hidden_feature, hidden_feature),     
            # MyBatchNorm1d(hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, hidden_feature),       
            # MyBatchNorm1d(hidden_feature),
            MyReLU(),
            MyLinear(hidden_feature, output_feature)
        )  
        self.classify = nn.Softmax(dim=1)
        
    def forward(self, input):
        X = self.flatten(input)
        X = self.mlp(X)
        logits = self.classify(X)    
        return logits