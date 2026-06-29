from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import TensorDataset
from torchvision.datasets import MNIST, CIFAR10, FashionMNIST, CelebA
from torchvision.transforms import ToTensor, InterpolationMode, transforms
from torch.utils.data import random_split
from torch.utils import data
from model_manager import *  # 用于 get_criterion
import torch

import random
from PIL import Image
import numpy as np
import os

ROOT = "../data/"
BATCH_SIZES = {
    'mnist': 128,
    'fashion mnist': 400,
    'cifar 10': 128,
    'celeba': 128,
}


def get_batch_size(dataset_name):
    return BATCH_SIZES[dataset_name]


# =============================================================
# Dirichlet non-IID 划分函数（MNIST / FMNIST / CIFAR10 通用）
# =============================================================
def split_dataset_dirichlet(train_ds, num_clients, alpha=0.3, num_classes=10):
    """
    用 Dirichlet(α) 把 train_ds 按标签分布 non-IID 划分到 num_clients 个子集。
    返回：长度为 num_clients 的 Dataset 列表，每个是一个 Subset(train_ds, indices)
    """
    # 取标签向量（兼容 MNIST / FMNIST / CIFAR10）
    if hasattr(train_ds, "targets"):
        labels = np.array(train_ds.targets)
    elif hasattr(train_ds, "labels"):
        labels = np.array(train_ds.labels)
    else:
        raise ValueError("Unsupported dataset type for Dirichlet split: no 'targets' or 'labels'.")

    n_samples = len(labels)
    idxs = np.arange(n_samples)

    # 每个 client 的样本索引集合
    min_size = 0
    # 有些极端 alpha 会导致某些 client 为空，这里保证每个 client 至少有一个样本
    while min_size == 0:
        idx_batch = [[] for _ in range(num_clients)]
        for k in range(num_classes):
            idx_k = idxs[labels == k]
            np.random.shuffle(idx_k)

            # Dirichlet(α) 采样每个 client 在该类中的比例
            proportions = np.random.dirichlet(alpha * np.ones(num_clients))

            # 转成切分边界
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            split = np.split(idx_k, proportions)
            for client_id in range(num_clients):
                idx_batch[client_id].extend(split[client_id].tolist())

        min_size = min(len(idx_j) for idx_j in idx_batch)

    # 可选：再打乱一下每个 client 内部的顺序
    client_datasets = []
    for idx_list in idx_batch:
        random.shuffle(idx_list)
        client_datasets.append(data.Subset(train_ds, idx_list))

    return client_datasets


# =============================================================
# 主入口：根据数据集名称 + non_iid 配置，返回训练子集列表 & 验证集
# =============================================================
def get_datasets(dataset_name, **kwargs):
    """
    返回 (train_sets_list, val_ds)

    - 默认（non_iid=False）：
        返回 [base_train_ds] 这样的列表，后续 Trainer 内部自行处理采样。
    - 如果 kwargs 中有：
        non_iid = True, non_iid_alpha = 0.3, count = client_count
      则对 base_train_ds 做 Dirichlet non-IID 划分，返回每个客户端一个子数据集。
    """
    print(f"Loading {dataset_name} dataset.")
    global ROOT

    # 读取 non-IID 配置
    non_iid = kwargs.get("non_iid", False)
    non_iid_alpha = kwargs.get("non_iid_alpha", 0.3)
    client_count = kwargs.get("count", None)

    # 先得到一个“全局训练集 base_train_ds”和“验证集 val_ds”
    if dataset_name == "mnist":
        dataset = MNIST(root=ROOT, download=True, transform=ToTensor())
        val_size = 10000
        train_size = len(dataset) - val_size
        base_train_ds, val_ds = random_split(dataset, [train_size, val_size])
        num_classes = 10

    elif dataset_name == "cifar 10":
        # CIFAR10 支持数据增强（默认 True）
        use_data_aug = kwargs.get("use_data_aug", True)
        base_train_ds, val_ds = cifar10_get_datasets(ROOT, use_data_aug=use_data_aug)
        num_classes = 10

    elif dataset_name == 'fashion mnist':
        base_train_ds = FashionMNIST(
            ROOT + "Fashion MNIST/train_data",
            download=True, train=True, transform=ToTensor()
        )
        val_ds = FashionMNIST(
            ROOT + "Fashion MNIST/test_data",
            download=True, train=False, transform=ToTensor()
        )
        num_classes = 10

    elif dataset_name == 'celeba':
        # celeba 依然用原来的“每个 client 一个 CelebaDataset”的逻辑
        return load_celeba_for_population(**kwargs)

    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    # ========= 根据 non_iid 开关决定如何返回 train_sets_list =========
    if non_iid:
        if client_count is None:
            raise ValueError(
                "non_iid=True 但没有在 kwargs 中提供 'count'（客户端数量），"
                "请在 run(...) 调用时传入 count=client_count。"
            )
        print(f"[Data] Using Dirichlet non-IID split: alpha={non_iid_alpha}, clients={client_count}")
        train_sets_list = split_dataset_dirichlet(
            base_train_ds,
            num_clients=client_count,
            alpha=non_iid_alpha,
            num_classes=num_classes
        )
    else:
        # 旧行为：返回一个大 train_ds
        train_sets_list = [base_train_ds]

    return train_sets_list, val_ds


# =============================================================
# CIFAR-10 / CelebA 原有数据加载函数
# =============================================================
def cifar10_get_datasets(data_dir, use_data_aug=True):
    if use_data_aug:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010))
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010))
        ])

    train_dataset = CIFAR10(root=data_dir, train=True,
                            download=True, transform=train_transform)

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    test_dataset = CIFAR10(root=data_dir, train=False,
                           download=True, transform=test_transform)
    return train_dataset, test_dataset


def celeba_get_datasets(data_dir, use_data_aug=True, label_indices=[31], **kwargs):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    target_transform = None
    if label_indices:
        target_transform = lambda x: int(x[label_indices])

    if use_data_aug:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])

    train_dataset = CelebA(root=data_dir, split='train',
                           target_type='attr',
                           transform=train_transform,
                           target_transform=target_transform,
                           download=False)

    test_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    test_dataset = CelebA(root=data_dir, split='test',
                          target_type='attr',
                          transform=test_transform,
                          target_transform=target_transform,
                          download=False)

    return train_dataset, test_dataset


# =============================================================
# 评估函数（原样保留）
# =============================================================
def evaluate_on_dataloader(model, dataset_name, dataloader):
    model_initial_training = model.training
    model.eval()

    device = next(model.parameters()).device
    total_loss = 0
    count = 0
    corrects = 0
    data_count = 0
    criterion = get_criterion(dataset_name)
    result = {}

    with torch.no_grad():
        for data_batch in dataloader:
            Xb, yb = data_batch
            Xb, yb = Xb.to(device), yb.to(device)
            outputs = model(Xb)
            loss = criterion(outputs, yb)
            preds = torch.argmax(outputs, dim=1)
            corrects += float(torch.sum((preds == yb).float()))
            data_count += float(Xb.shape[0])
            total_loss += float(loss)
            count += 1
            del Xb, yb
    result["Loss"] = (total_loss / count)
    result["Accuracy"] = (corrects / data_count)

    model.train(model_initial_training)
    return result


# =============================================================
# 一些自定义 Dataset（原样保留）
# =============================================================
class CustomDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
        assert len(X) == len(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CelebaDataset(Dataset):

    def __init__(self, img_id_list, attr_list, train):
        self.img_id_list = img_id_list
        self.attr_list = attr_list
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        if train:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(100),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(100),
                transforms.CenterCrop(100),
                transforms.ToTensor(),
                normalize
            ])
        assert len(img_id_list) == len(attr_list)

    def __len__(self):
        return len(self.img_id_list)

    def __getitem__(self, idx):
        img_name = os.path.join("data", "celeba", "img_align_celeba", self.img_id_list[idx])
        image = Image.open(img_name)
        x = self.transform(image)
        y = self.attr_list[idx]
        return x, torch.tensor(y, dtype=torch.int64)


def load_celeba_for_population(count, train_percent=0.8, **kwargs):
    data_dict = torch.load("data/celeba/celeba_min_10.torch")
    user_num_sample = data_dict['user_num_sample']
    random.shuffle(user_num_sample)
    all_data = data_dict['user_data']

    train_dictionaries = {}
    for i in range(count):
        train_dictionaries[i] = {
            'img_id_list': [],
            'attr_list': []
        }

    test_img_id_list, test_attr_list = [], []
    group_id = 0
    for pair in user_num_sample:
        user, num_sample = pair
        train_count = int(train_percent * num_sample)
        user_data = all_data[user]
        x, y = user_data['x'], user_data['y']
        train_group = train_dictionaries[group_id]
        train_group['img_id_list'] += x[:train_count]
        train_group['attr_list'] += y[:train_count]
        test_img_id_list += x[train_count:]
        test_attr_list += y[train_count:]
        group_id += 1
        if group_id == count:
            group_id = 0

    train_sets_list = []
    for gid, train_data in train_dictionaries.items():
        train_sets_list.append(CelebaDataset(
            img_id_list=train_data['img_id_list'],
            attr_list=train_data['attr_list'],
            train=True
        ))
    validation_set = CelebaDataset(test_img_id_list, test_attr_list, False)
    return train_sets_list, validation_set
