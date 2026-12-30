# WaveGlow · 评测方法

[简体中文](README.zh-CN.md) · [English](README.md) · [评测](EVALUATION.zh-CN.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

## 样本和判定

输入由以下脚本和固定种子生成。用例表给出进程起始种子，实际种子及张量统计见每行的 JSON。

[case.py](tests/case.py) · [verify.py](tests/verify.py) · [test-suite.json](test-suite.json)

设备结果必须在第 0 个可见设备上，参考在 CPU。要求形状相同、非空、有限，逐元素绝对误差不超过 `1e-4 + 1e-3 × abs(CPU)`，指定精确字段要求完全相等。

原版和只修导入的对照需复现记录的错误。下表的通过表示符合预期，占位空格表示该进程没有数值对照。

|用例|代码|种子|退出码|比较元素|最大绝对误差|判定|
|---|---|---:|---:|---:|---:|---|
|[stock](records/stock.json)|stock|231219|1|0|—|符合|
|[patched](records/patched.json)|candidate|231219|0|73,728|1.232e-06|符合|

## 复跑一个用例

先按[项目首页](README.zh-CN.md)准备环境与源码。以下命令只复跑一个补丁用例。


```bash
python3 -IB evaluate.py --run --archive upstream.tar.gz --case patched
```


## 常见问题

- 归档摘要不同请核对提交和归档来源，保留原验收文件。
- 若有多张可见卡，请在已分配的单设备环境运行。
- 找不到模块时先确认激活了虚拟环境并安装厂商基础包。避免用通用 PyTorch 替换沐曦版。

## 证据边界

对应 12 月 22 日的补丁和对照。后续试验保留 JIT 也能通过。不能断言 JIT 是根因。请在独立串行进程使用。 含重复比较。此处记录的是功能结果，正式 E2/E3 和性能评估仍待完成。

公开脚本接受普通非特权用户。原始执行器的摘要、退出码和数值统计来自本机回执。为避免泄露机器路径，本仓保留结构化结果和日志摘要。

价值参考 · 67.50/100 · 3/3/3/2/2 · 用户场景、MACA 缺口、交付增量、复用、可维护性。
