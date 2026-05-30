import copy
import torch
import torch.nn as nn
import torch.optim as optim
from get_dataset import get_dataset_video, use_dataset_video
from model import MaskNet
from train_process import *
from utils import data_init, frames_init

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epoch = 20

model_global = MaskNet()
model_global.to(device)

criterion = nn.BCELoss()
criterion = criterion.to(device)


def dataset_init():
    data_init()
    frames_init()


def train_with_model(model_global, file, category='bike_frames'):
    trainloader, testloader = get_dataset_video(category=category, batch_size=16)
    model = copy.deepcopy(model_global)
    model.to(device)
    learning_rate = 1e-4
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.999), weight_decay=1e-5, amsgrad=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    save_train_process_video(model=model, device=device, epochs=epoch, trainloader=trainloader,
                             testloader=testloader, criterion=criterion, optimizer=optimizer,
                             scheduler=scheduler, file=file)


def plt_with_model(file):
    plt_train_process_video(file, save_image=True)


def use_with_model(model_global, file, category='bike_frames'):
    useloader = use_dataset_video(category=category)
    model = copy.deepcopy(model_global)
    save_out_video(model=model, device=device, useloader=useloader, file=file)
    save_motion_weight(file=file)


def motion_weight_train(category, file, only_use=False):
    if only_use:
        pass
    else:
        train_with_model(model_global, file=file, category=category)
        plt_with_model(file=file)
    use_with_model(model_global, file, category=category)


if __name__ == '__main__':
    dataset_init()
    motion_weight_train(file='./results/motion_weight/bike_car', category='bike_car_frames', only_use=False)
