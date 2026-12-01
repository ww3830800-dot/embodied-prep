"""看一眼 MNIST 数据管道（W4 D1 用，只读，不训练）。

用法（在仓库根目录）：
    .conda\\python.exe tools\\peek_data.py

它只做一件事：把 dataset / DataLoader 的输出摊开给你看，
让你在写训练循环之前先确认"我拿到的东西到底是什么形状、什么范围"。
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = Path("data")


def describe_batch(x: torch.Tensor, y: torch.Tensor) -> None:
    print(f"  x.shape      : {tuple(x.shape)}   (batch, 通道, 高, 宽)")
    print(f"  x.dtype      : {x.dtype}")
    print(f"  x.min/max    : {x.min().item():.3f} / {x.max().item():.3f}   <- ToTensor 已压到 [0,1]")
    print(f"  x.mean/std   : {x.mean().item():.3f} / {x.std().item():.3f}")
    print(f"  y.shape      : {tuple(y.shape)}   (batch,)")
    print(f"  y[:10]       : {y[:10].tolist()}")


def main() -> int:
    raw = DATA_ROOT / "MNIST" / "raw" / "train-images-idx3-ubyte"
    if not raw.exists():
        print("没找到本地 MNIST。先确认 data/MNIST/raw/ 下有 4 个 *-ubyte 文件；")
        print("缺的话跑一遍下载（会联网，约 11 MB）：")
        print("    .conda\\python.exe -c \"from torchvision import datasets; datasets.MNIST('data', train=True, download=True)\"")
        return 1

    # 1) Dataset：一张一张地给
    to_tensor = transforms.ToTensor()
    train_set = datasets.MNIST(DATA_ROOT, train=True, download=False, transform=to_tensor)
    test_set = datasets.MNIST(DATA_ROOT, train=False, download=False, transform=to_tensor)

    print("== Dataset ==")
    print(f"  train: {len(train_set)} 张   test: {len(test_set)} 张")
    img, label = train_set[0]
    print(f"  单张样本: image {tuple(img.shape)}, label {label} (int)")

    # 2) 类别分布：不均衡会影响你怎么读准确率
    train_labels = torch.tensor([train_set[i][1] for i in range(len(train_set))])
    counts = torch.bincount(train_labels, minlength=10)
    print(f"  各类样本数: {counts.tolist()}  (均值 {counts.float().mean():.0f})")

    # 3) DataLoader：一批一批地给
    print("\n== DataLoader ==")
    loader = DataLoader(train_set, batch_size=64, shuffle=True)
    x, y = next(iter(loader))
    describe_batch(x, y)
    print(f"  一个 epoch 的步数: {len(loader)}  (= 60000 / 64 向上取整)")

    # 4) 打乱与否：同一个 seed 下看第一批是否一样
    print("\n== shuffle 的作用 ==")
    a = next(iter(DataLoader(train_set, batch_size=8, shuffle=False)))[1].tolist()
    b = next(iter(DataLoader(train_set, batch_size=8, shuffle=False)))[1].tolist()
    print(f"  shuffle=False 连续两次: {a} / {b}   <- 一样")
    c = next(iter(DataLoader(train_set, batch_size=8, shuffle=True)))[1].tolist()
    print(f"  shuffle=True  再取一次: {c}   <- 不同")

    print("\n一句话：Dataset 管'怎么取一张'，DataLoader 管'怎么组一批、要不要打乱'。")
    print("下一步：新建 src/mnist.py，把上面这几行搬进去，就是你训练脚本的数据部分。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())