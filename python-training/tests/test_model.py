import torch
from ecgtrain.model import ECGLeadCNN
from train import multilabel_accuracies
import numpy as np

def test_single_lead_contract():
    model=ECGLeadCNN(1,71)
    assert sum(p.numel() for p in model.parameters())==28615
    assert model(torch.zeros(2,1,2500),torch.zeros(2,8)).shape==(2,71)

def test_multilead_contract():
    model=ECGLeadCNN(12,71)
    assert sum(p.numel() for p in model.parameters())==30199
    assert model(torch.zeros(2,12,2500),torch.zeros(2,8)).shape==(2,71)

def test_multilabel_accuracies():
    targets=np.array([[1,0,1],[0,0,1]],dtype=np.float32)
    scores=np.array([[0.9,0.2,0.7],[0.1,0.8,0.6]],dtype=np.float32)
    label_acc,exact_acc=multilabel_accuracies(targets,scores,np.array([True,True,True]))
    assert label_acc == 5/6
    assert exact_acc == 0.5
