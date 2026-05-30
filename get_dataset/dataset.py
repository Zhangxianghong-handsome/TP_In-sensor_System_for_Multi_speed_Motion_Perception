from natsort import natsorted
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
import os


def get_dataset_video(root_dir=None, batch_size=4, category="bike_car_frames"):
    if root_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, '..'))
        root_dir_data = os.path.join(project_root, 'dataset', 'video_frame', category)
        root_dir_label = os.path.join(project_root, 'dataset', 'video_mark_frame', category)
    else:
        root_dir_data = os.path.join(root_dir, 'dataset', 'video_frame', category)
        root_dir_label = os.path.join(root_dir, 'dataset', 'video_mark_frame', category)

    if os.path.exists(root_dir_data) & os.path.exists(root_dir_label):
        pass
    else:
        print("文件夹路径错误")
        return None, None

    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    dataset = VideoMaskDataset(root_dir_data, root_dir_label, transform=transform)
    total_indices = list(range(len(dataset)))
    test_indices = total_indices[::4]
    if len(test_indices) == len(total_indices):
        test_indices = test_indices[:-1]

    train_indices = [i for i in total_indices if i not in test_indices]
    # 构造 DataLoader
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_indices), batch_size=1, shuffle=False)
    for x, y in train_loader:
        print(f"训练图像形状: {x.shape}, 标签形状: {y.shape}")
        break
    return train_loader, test_loader


def use_dataset_video(root_dir=None, batch_size: int = 1, category: str = "bike_frames"):
    if root_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, '..'))
        root_dir_data = os.path.join(project_root, 'dataset', 'video_frame', category)
        root_dir_label = os.path.join(project_root, 'dataset', 'video_mark_frame', category)
    else:
        root_dir_data = os.path.join(root_dir, 'dataset', 'video_frame', category)
        root_dir_label = os.path.join(root_dir, 'dataset', 'video_mark_frame', category)

    if os.path.exists(root_dir_data) & os.path.exists(root_dir_label):
        pass
    else:
        print("文件夹路径错误")
        return None

    # 定义数据转换操作
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    dataset = VideoMaskDataset(root_dir_data, root_dir_label, transform=transform)
    use_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for x, y in use_loader:
        print(f"使用图像形状: {x.shape}, 标签形状: {y.shape}")
        break
    return use_loader


class VideoMaskDataset(Dataset):
    def __init__(self, frames_dir, masks_dir, transform=None):
        self.frames = natsorted([os.path.join(frames_dir, f) for f in os.listdir(frames_dir)])
        self.masks = natsorted([os.path.join(masks_dir, f) for f in os.listdir(masks_dir)])
        self.transform = transform
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):

        frame = Image.open(self.frames[idx]).convert("RGB")
        mask = Image.open(self.masks[idx]).convert("L")
        frame = frame.resize((480, 240), Image.BOX)
        mask = mask.resize((32, 32), Image.BOX)

        if self.transform:
            frame = self.transform(frame)
            mask = self.transform(mask)
        else:
            frame = self.to_tensor(frame)
            mask = self.to_tensor(mask)

        mask = (mask > 0.5).float()
        return frame, mask
