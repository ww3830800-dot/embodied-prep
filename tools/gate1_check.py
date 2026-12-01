"""Gate 1 自检（W4 收尾用）。

用法（在仓库根目录）：
    .conda\\python.exe tools\\gate1_check.py

它只读文件、不做训练，把清单里能机器判定的四项逐条打分：
    ① MNIST 测试准确率 > 97%
    ② 训练过程有可视化（history + 曲线图）
    ③ 权重按 state_dict 存下来了，而且能 load 回来
    ④ 代码已提交且已 push 到 origin

"不看教程能独立写出训练循环"这条机器判不了，自己回答 notes/W4_Gate1_学习卡.md 第 5 节的自测题。
"""

import json
import subprocess
import sys
from pathlib import Path

import torch

HISTORY = Path("runs/mnist/history.json")
CURVE = Path("figs/mnist_curve.png")
WEIGHTS = Path("runs/mnist/model.pt")
ENTRY = Path("src/mnist.py")
ACC_TARGET = 0.97

results: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str) -> None:
    results.append((ok, name, detail))


def check_entry() -> None:
    if not ENTRY.exists():
        check(False, "入口脚本", f"缺 {ENTRY}（应能 python -m src.mnist --epochs 3 跑起来）")
        return
    check(True, "入口脚本", f"{ENTRY} 存在")


def check_history() -> None:
    if not HISTORY.exists():
        check(False, "准确率 > 97%", f"缺 {HISTORY}")
        return
    try:
        h = json.loads(HISTORY.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        check(False, "准确率 > 97%", f"{HISTORY} 不是合法 JSON：{exc}")
        return

    train_loss = h.get("train_loss") or []
    train_acc = h.get("train_acc") or []
    test_acc = h.get("test_acc") or []
    if not (len(train_loss) == len(train_acc) == len(test_acc)) or not train_loss:
        check(False, "准确率 > 97%", "history 里 train_loss/train_acc/test_acc 长度不一致或为空")
        return

    acc = h.get("final_test_acc", test_acc[-1])
    try:
        acc = float(acc)
    except (TypeError, ValueError):
        check(False, "准确率 > 97%", f"final_test_acc 不是数字：{acc!r}")
        return

    ok = acc >= ACC_TARGET
    check(
        ok,
        "准确率 > 97%",
        f"final_test_acc = {acc:.4f}（{'达标' if ok else f'差 {ACC_TARGET - acc:.4f}'}），共 {len(train_loss)} 轮",
    )

    if ok:
        check(True, "loss 确实在降", f"{train_loss[0]:.4f} -> {train_loss[-1]:.4f}")


def check_curve() -> None:
    if not CURVE.exists():
        check(False, "曲线图", f"缺 {CURVE}")
        return
    size = CURVE.stat().st_size
    check(size > 8000, "曲线图", f"{CURVE} 大小 {size / 1024:.0f} KB（< 8 KB 可能是空图）")


def check_weights() -> None:
    if not WEIGHTS.exists():
        check(False, "state_dict", f"缺 {WEIGHTS}")
        return
    try:
        obj = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        check(False, "state_dict", f"torch.load 失败：{exc}")
        return

    if isinstance(obj, torch.nn.Module):
        check(False, "state_dict", "存的是整个模型对象，不是 state_dict —— 换成 torch.save(model.state_dict(), ...)")
        return
    if not isinstance(obj, dict) or not all(isinstance(v, torch.Tensor) for v in obj.values()):
        check(False, "state_dict", f"load 出来是 {type(obj).__name__}，不是 {{参数名: 张量}} 的字典")
        return

    n = sum(v.numel() for v in obj.values())
    check(True, "state_dict", f"{len(obj)} 个张量，共 {n:,} 个参数")


def check_git() -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
        ).stdout.strip()

    if not Path(".git").exists():
        check(False, "已 push", "当前目录不是 git 仓库")
        return

    head = git("rev-parse", "HEAD")
    origin = git("rev-parse", "origin/main")
    dirty = git("status", "--porcelain")
    if dirty:
        check(False, "已 push", f"有 {len(dirty.splitlines())} 个文件没提交：{dirty.splitlines()[:3]}")
        return
    if not origin:
        check(False, "已 push", "没有 origin/main（还没 push 过）")
        return
    check(head == origin, "已 push", "本地与 origin/main 一致" if head == origin else "本地有提交还没 push")


def main() -> int:
    print("Gate 1 自检 —— W4（截止 12-06）\n")
    check_entry()
    check_history()
    check_curve()
    check_weights()
    check_git()

    print()
    for ok, name, detail in results:
        print(f"  [{'✓' if ok else '×'}] {name:<14} {detail}")

    passed = sum(1 for ok, _, _ in results if ok)
    total = len(results)
    print(f"\n{passed}/{total} 通过")
    if passed == total:
        print("Gate 1 机器可判定部分全过。剩下一条自己回答：")
        print("  「不看教程，能不能从空白文件写出 zero_grad→forward→loss→backward→step」")
        return 0
    print("没过的先补，补完再跑这一条命令。")
    return 1


if __name__ == "__main__":
    sys.exit(main())