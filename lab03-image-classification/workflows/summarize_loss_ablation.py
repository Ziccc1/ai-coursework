"""Write the report from completed loss-ablation metrics and epoch logs."""

import csv
from statistics import mean

from cifar10.config import read_json
from workflows.run_loss_ablation import LOSSES, OUTPUT


NAMES = dict(zip(LOSSES, ("标准交叉熵", "标签平滑", "Focal Loss")))


def main():
    results = read_json(OUTPUT / "comparison.json")
    if not results.get("complete"):
        raise ValueError("The loss comparison is still running.")
    lines = ["# R2 损失函数对照", "",
             "三种训练目标使用相同的 ImageNet 初始化、增强 E、80 轮计划及数据划分。"
             "标签平滑系数为 0.1，Focal Loss 使用 γ＝2、各类等权。"
             "最佳检查点按验证准确率选择。NLL 使用普通交叉熵，ECE 使用 15 个等宽置信度分箱。"]
    for split, title in (("validation", "验证集"), ("test", "测试集")):
        if not results[split]:
            continue
        lines.extend(["", f"## {title}", "", "| 损失函数 | 种子 | 轮次 | 准确率 | NLL | ECE |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key, item in results[split].items():
            loss, seed = key.split("/")
            lines.append(f"| {NAMES[loss]} | {seed} | {item['epoch']} | {item['accuracy']:.2%} | "
                         f"{item['nll']:.4f} | {item['ece']:.2%} |")
    val = results["validation"]
    base = val["cross_entropy/42"]
    lines.extend(["", "## 分析", ""])
    for loss in LOSSES[1:]:
        item = val[f"{loss}/42"]
        delta = (item["accuracy"] - base["accuracy"]) * 100
        changes = [(100 * (a - b), name) for a, b, name in zip(
            item["per_class_accuracy"], base["per_class_accuracy"], base["classes"])]
        low, high = min(changes), max(changes)
        directory = OUTPUT / loss / "seed_42"
        with (directory / "history.csv").open(newline="", encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        late = mean(float(row["val_accuracy"]) for row in history[-10:])
        lines.append(f"- {NAMES[loss]}相对交叉熵变化 {delta:+.2f} 个百分点，末十轮平均验证准确率为 {late:.2%}。"
                     f"逐类变化范围为 {low[1]} {low[0]:+.2f} 到 {high[1]} {high[0]:+.2f} 个百分点。"
                     f"NLL 变化 {item['nll']-base['nll']:+.4f}，ECE 变化 "
                     f"{100*(item['ece']-base['ece']):+.2f} 个百分点。")
    replication = results.get("replication")
    if replication:
        gains = '、'.join(f"{gain:+.2f}" for gain in replication["paired_gain_pp"])
        lines.extend(["", f"种子 42、43、44 的配对验证增益分别为 {gains} 个百分点，"
                      f"均值 {replication['mean_gain_pp']:+.2f}，样本标准差 {replication['sample_sd_pp']:.2f}。"
                      "种子 42 用于筛选，43 和 44 用于复跑。"])
    else:
        lines.extend(["", "两种方案的验证准确率增益均低于预设的 0.30 个百分点筛选门槛。"
                      "现有结果适合记录为种子 42 的探索性对照。"])
    if results["test"]:
        candidate = replication["candidate"]
        test = results["test"]
        gains = [100 * (test[f"{candidate}/{seed}"]["accuracy"] - test[f"cross_entropy/{seed}"]["accuracy"])
                 for seed in (42, 43, 44)]
        lines.extend(["", f"测试集三种子平均配对增益为 {mean(gains):+.2f} 个百分点，"
                      f"样本标准差为 {stdev(gains):.2f}。"])
    (OUTPUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
