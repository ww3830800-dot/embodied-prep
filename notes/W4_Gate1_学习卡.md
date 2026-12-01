# W4 学习卡：PyTorch 基础（下）+ Gate 1

> 周期：2026.11.30 – 12.06 ｜ Gate 1 截止：**12-06（周日）**
> 交付：MNIST 测试准确率 > 97% ｜ 能裸写训练循环 ｜ 有曲线图 ｜ 已 push

---

## 0. 环境已经搭好了（别在这里浪费时间）

W4 的前置条件我今晚已经替你处理完，你**直接开始学**：

| 事项 | 状态 |
|---|---|
| `torchvision 0.29.2` | 已装进 `.conda`（`import torchvision` 可跑） |
| MNIST 数据 | 已下载解压到 `data/MNIST/raw/`（6 万训练 + 1 万测试，不再联网下载） |
| 验证 | `.conda\python.exe tools\peek_data.py` |

`torch 2.14.1+cpu`、`CUDA=False`。**这个任务不需要 GPU**：28×28 的 MLP 在 CPU 上 3–5 分钟一个 epoch。别去租卡。

```bash
# 在仓库根目录
.conda\python.exe tools\peek_data.py
```

看到 `train 60000 / test 10000`、一个 `[64, 1, 28, 28]` 的 batch，说明数据管道通了。

---

## 1. 四天节奏（总投入 ≈ 11h，按 20h/周打了折，因为环境已经省下 2h）

| 天 | 时长 | 只做一件事 | 通过标准 |
|---|---|---|---|
| **D1 今晚 12-01** | 40–60 min | 看懂 `Dataset` → `DataLoader` 这条管道 | 能不看代码说出 `batch_size`、`shuffle`、`num_workers` 各自影响什么 |
| **D2 12-02~12-04** | 2 × 1h（碎片） | 写模型 + 训练循环骨架，跑通 1 个 epoch | 1 epoch 后 loss 明显下降（< 2.0），train acc 冒头（> 60%） |
| **D3 12-05 周六** | 4h | 完整训练到 > 97%，记录 history，画曲线 | `history.json` 有每轮 loss/acc；`figs/mnist_curve.png` 成图 |
| **D4 12-06 周日** | 3h | `state_dict` 保存 + 断点续训 + README + push + 自检 | `tools\gate1_check.py` 全绿 |

> 规则没变：**没有交付物的一周等于没做**。D3 结束时如果还在 90%，D4 优先调参到 97%，宁可把"断点续训"降到"能保存能加载"。

---

## 2. 概念讲解（够用版，不求全）

### 2.1 两层循环：epoch 与 batch

```
for epoch in range(epochs):          # 把 6 万张图看一遍 = 1 个 epoch
    for x, y in train_loader:        # 每次拿 batch_size 张 = 1 步
        5 步更新
```

`60000 / 64 ≈ 938` 步一个 epoch。**epoch 是"看了几遍数据"，step 是"参数更新了几次"**——写日志时说清是哪个。

### 2.2 训练循环的 5 步（背下来，这就是 Gate 1 的内核）

```
optimizer.zero_grad()      # 1. 清掉上一批的梯度（不清会累加）
logits = model(x)          # 2. 前向
loss = criterion(logits, y) # 3. 算损失
loss.backward()            # 4. 反向，把梯度写进 param.grad
optimizer.step()           # 5. 按梯度更新参数
```

一句话理解：**`backward()` 只负责算梯度，`step()` 才改参数。** 忘了 `zero_grad()` 是最常见的 bug——梯度会跨 batch 累加，loss 曲线看着在抖，其实在乱走。

### 2.3 `model.train()` / `model.eval()` 与 `torch.no_grad()`

- 它们在切换 **Dropout / BatchNorm** 的行为：训练时 Dropout 随机丢、BN 用当前 batch 统计；评估时 Dropout 关闭、BN 用滑动平均。
- **只调 `eval()` 不够**，评估还要 `with torch.no_grad():`——否则会建计算图，显存/内存白白涨，速度慢一倍。
- 最经典的错误：评估完忘了切回 `model.train()`，下一轮训练就带着 eval 的行为跑。

### 2.4 准确率怎么统计

不要"每个 batch 的 acc 求平均"（batch 大小不一致时会失真）。正确做法是**累计**：

```
correct += (logits.argmax(dim=1) == y).sum().item()
total   += y.size(0)
acc = correct / total
```

`logits` 是 `[batch, 10]`，`argmax(dim=1)` 才是"猜的是哪个数字"。

### 2.5 `state_dict`、保存与断点续训

- `state_dict` = 一个 `{参数名: 张量}` 的字典。**它不是模型对象**，是权重快照。
- 存：`torch.save(model.state_dict(), "runs/mnist/model.pt")`
- 载：`model.load_state_dict(torch.load(path))`（先要有同结构的模型）
- **断点续训**要存三样：`model.state_dict()`、`optimizer.state_dict()`、当前 `epoch`。少存 optimizer 会丢掉动量，恢复后曲线会跳一下。

### 2.6 可视化

W4 只要求"有曲线"，不要求 tensorboard。**建议先用 matplotlib 落盘**（你 W3 已经会了）：

- 训练时把每轮 `train_loss` / `train_acc` / `test_acc` 追加进 list
- 结束后写 `runs/mnist/history.json`，并画 `figs/mnist_curve.png`（双 y 轴：loss 一条、acc 一条）

tensorboard 想装也行（`pip install tensorboard`），但它是加分项，不是 Gate 1 的必选项。

---

## 3. 交付物契约（我会照这个检查）

```
runs/mnist/model.pt          # state_dict（能 load 回同结构模型）
runs/mnist/history.json      # {"epochs": [...], "train_loss": [...], "train_acc": [...], "test_acc": [...], "final_test_acc": 0.97xx, "config": {...}}
figs/mnist_curve.png         # loss + acc 双曲线
src/mnist.py                 # 入口：python -m src.mnist --epochs 3
```

`history.json` 的字段名别改，`tools/gate1_check.py` 按这个读。自检：

```bash
.conda\python.exe -m pytest -q          # 原有的 8 个测试必须还全绿
.conda\python.exe tools\gate1_check.py  # Gate 1 四项硬指标
```

---

## 4. 常见坑（W4 会踩的，按出现概率排）

| 坑 | 症状 | 处理 |
|---|---|---|
| 对 `ToTensor()` 后的数据再 `/255` | 像素全在 0–0.004，训练不动 | `ToTensor()` 已经把 `[0,255]` 压到 `[0,1]`，**不要再除** |
| 测试集 `shuffle=True` | 结果不可复现 | 测试 loader 永远 `shuffle=False` |
| 用训练集算 test acc | 准确率虚高 99%+ | 测试准确率只来自 `test_loader` |
| 忘了 `model.train()` | 第二轮开始 acc 掉 | 训练前显式调一次 |
| `num_workers>0` 在 Windows 报错 | 卡死 / `RuntimeError` | 入口写 `if __name__ == "__main__":`，或先设 `num_workers=0` |
| 网络结构最后一层没接 `Linear(·, 10)` | shape 不匹配 | 输入 `x.view(x.size(0), -1)` 拉平成 784 |
| 学得太慢 | 10 轮还在 90% | MLP 784-128-10 + Adam(lr=1e-3) + 3–5 轮就能 >97% |

---

## 5. 自测题（D4 前能答出来，才算过 Gate 1）

1. `loss.backward()` 和 `optimizer.step()` 各自改了什么？
2. 为什么评估要 `torch.no_grad()`？不加会怎样（说两个后果）？
3. 断点续训要存哪三样？只存 `state_dict` 会丢什么？
4. batch 内 acc 求平均 vs 全局累计，什么时候两者会差很多？
5. 你的 `history.json` 里 loss 下降但 test acc 不动，先查哪三处？

答不上来的题，就是 D2 要补的地方。

---

## 6. 卡住怎么办

- 同一个报错 **超过 3 小时**：把完整 traceback + 你最后改的一行贴给我，别硬耗。
- 先自查顺序：shape → dtype → device → 是否 `train()/eval()` → 数据是否被归一化两次。
- Gate 1 失败处理（按原清单）：写不出训练循环 → 回头重做 W3 的手写线性回归循环，别硬推。

---

## 7. 今天的 25 分钟（现在就能做）

1. 跑 `tools\peek_data.py`，看输出（3 min）
2. 新建 `src/mnist.py`，只写**数据部分**：`transforms` + `MNIST` + 两个 `DataLoader`，`if __name__ == "__main__":` 里打印一个 batch 的 shape（15 min）
3. 回答 2.2 那 5 步分别对应代码哪一行（嘴上过一遍，7 min）

做完这三步，W4 就算正式开始了——你已经从"要装环境"跳到"能写第一行训练代码"。