import os
import time
import cv2
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from natsort import natsorted
from torchvision.transforms import functional as TF


def save_train_process_video(model, device, epochs, trainloader, testloader, criterion, optimizer, file='./results',
                             scheduler=None):
    os.makedirs(file, exist_ok=True)
    model = model.to(device)
    epoch_losses = []
    epoch_dice_train = []
    epoch_dice_test = []
    epoch_times = []

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        dice_loss = 0.0

        for batch_idx, (inputs, labels) in enumerate(trainloader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss_dice = dice(outputs, labels)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            dice_loss += loss_dice.item()

            if (batch_idx + 1) % 30 == 0:
                avg_loss = running_loss / (batch_idx + 1)
                avg_ssim = dice_loss / (batch_idx + 1)
                print(f"Epoch [{epoch + 1}/{epochs}], Batch [{batch_idx + 1}/{len(trainloader)}], "
                      f"Train Loss: {avg_loss:.4f}, Train Dice: {avg_ssim:.4f}")
        epoch_dice_train.append(dice_loss / len(trainloader))
        epoch_losses.append(running_loss / len(trainloader))

        if scheduler is not None:
            scheduler.step()
        epoch_time = time.time() - start_time
        epoch_times.append(epoch_time)
        model.eval()
        dice_test = 0.0
        with torch.no_grad():
            for inputs, labels in testloader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss_dice = dice(outputs, labels)
                dice_test += loss_dice.item()
            epoch_dice_test.append(dice_test / len(testloader))
        print(f"\033[31mEpoch [{epoch + 1}/{epochs}], Train Loss: {epoch_losses[-1]:.4f}, "
              f"Train Dice: {epoch_dice_train[-1]:.4f}, Epoch Time: {epoch_time:.2f} sec, "
              f"Test Dice: {epoch_dice_test[-1]:.4f}\033[0m")
        with torch.no_grad():
            for inputs, labels in testloader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                for i in range(inputs.size(0)):
                    inputs_pil = TF.to_pil_image(inputs[i].cpu())
                    labels_pil = TF.to_pil_image(labels[i].squeeze(0).cpu())
                    output_pil = TF.to_pil_image(outputs[i].squeeze(0).cpu())
                    os.makedirs(os.path.join(file, 'output'), exist_ok=True)
                    inputs_pil.save(os.path.join(file, "output", f'input_{i}.png'))
                    labels_pil.save(os.path.join(file, 'output', f'label_{i}.png'))
                    output_pil.save(os.path.join(file, 'output', f'{epoch}_output_{i}.png'))
                break

    loss_df = pd.DataFrame(epoch_losses, columns=['Loss'])
    loss_df.to_csv(os.path.join(file, 'loss.csv'), index=False)

    time_df = pd.DataFrame(epoch_times, columns=['Time'])
    time_df.to_csv(os.path.join(file, 'time.csv'), index=False)

    ssim_train_df = pd.DataFrame(epoch_dice_train, columns=['Train DICE'])
    ssim_train_df.to_csv(os.path.join(file, 'dice_train.csv'), index=False)

    ssim_test_df = pd.DataFrame(epoch_dice_test, columns=['Test DICE'])
    ssim_test_df.to_csv(os.path.join(file, 'dice_test.csv'), index=False)

    torch.save(model.state_dict(), os.path.join(file, 'model_state.pth'))


def plt_train_process_video(file_path, save_image=False, image_filename="train_process.png"):
    loss_df = pd.read_csv(os.path.join(file_path, 'loss.csv'))
    time_df = pd.read_csv(os.path.join(file_path, 'time.csv'))
    dice_train_df = pd.read_csv(os.path.join(file_path, 'dice_train.csv'))
    dice_test_df = pd.read_csv(os.path.join(file_path, 'dice_test.csv'))
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Training Process Overview", fontsize=16)
    axs[0, 0].plot(loss_df['Loss'], color='blue')
    axs[0, 0].set_title('Loss per Epoch')
    axs[0, 0].set_xlabel('Epoch')
    axs[0, 0].set_ylabel('Loss')
    axs[0, 1].plot(time_df['Time'], color='orange')
    axs[0, 1].set_title('Time per Epoch')
    axs[0, 1].set_xlabel('Epoch')
    axs[0, 1].set_ylabel('Time (s)')
    axs[1, 0].plot(dice_train_df['Train DICE'], color='green')
    axs[1, 0].set_title('Train DICE per Epoch')
    axs[1, 0].set_xlabel('Epoch')
    axs[1, 0].set_ylabel('DICE')
    axs[1, 1].plot(dice_test_df['Test DICE'], color='red')
    axs[1, 1].set_title('Test DICE per Epoch')
    axs[1, 1].set_xlabel('Epoch')
    axs[1, 1].set_ylabel('DICE')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_image:
        os.makedirs(file_path, exist_ok=True)
        image_path = os.path.join(file_path, image_filename)
        plt.savefig(image_path)
        print(f"训练过程图像已保存至 {image_filename} in {file_path}")
    plt.pause(2)
    plt.close()


def save_out_video(model, device, useloader, file='./results'):
    os.makedirs(file, exist_ok=True)
    model.load_state_dict(torch.load(os.path.join(file, 'model_state.pth')))
    model = model.to(device)
    with torch.no_grad():
        bach_index = 0
        for inputs, labels in useloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            bach_index += 1
            for i in range(inputs.size(0)):
                for i in range(inputs.size(0)):
                    labels_pil = TF.to_pil_image(labels[i].squeeze(0).cpu())
                    output_pil = TF.to_pil_image(outputs[i].squeeze(0).cpu())
                    out_dir = os.path.join(file, 'output_use')
                    os.makedirs(out_dir, exist_ok=True)
                    output_png_path = os.path.join(out_dir, f'output_{bach_index}_{i}.png')
                    output_pil.save(output_png_path)
                    label_np = np.array(labels_pil)
                    output_np = np.array(output_pil)
                    pd.DataFrame(output_np).to_csv(output_png_path.replace(".png", ".csv"), index=False, header=False)


def save_motion_weight(file='./results'):
    input_path = os.path.join(file, 'output_use')
    output_path = os.path.join(file, 'output_weight')
    os.makedirs(output_path, exist_ok=True)
    frames = natsorted([
        os.path.join(input_path, f)
        for f in os.listdir(input_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))
    ])
    if len(frames) < 24:
        print("帧数少于24，无法计算平均。")
        return
    for i in range(0, len(frames), 24):
        if i + 24 > len(frames): break
        group = frames[i:i + 24]
        imgs = [cv2.imread(f, cv2.IMREAD_GRAYSCALE).astype(np.float32) for f in group]
        avg_img = np.mean(imgs, axis=0).astype(np.uint8)
        base_name = os.path.splitext(os.path.basename(group[0]))[0]
        out_name = f"{base_name}_{i + 1}_{i + 24}"
        out_img_path = os.path.join(output_path, f"{out_name}.png")
        cv2.imwrite(out_img_path, avg_img)
        out_csv_path = os.path.join(output_path, f"{out_name}.csv")
        pd.DataFrame(avg_img).to_csv(out_csv_path, index=False, header=False)

    print("✅ 所有平均帧已生成。")


def dice(output, target, smooth=1e-6):
    output_flat = output.view(output.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    intersection = (output_flat * target_flat).sum(1)
    union = output_flat.sum(1) + target_flat.sum(1)
    dice = (2. * intersection + smooth) / (union + smooth)
    loss = 1 - dice
    return loss.mean()
