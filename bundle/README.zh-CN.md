# WaveGlow · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [评测](EVALUATION.zh-CN.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

**FP32 可逆流的前向、反算及精度设置恢复**

本机原版与补丁配对复跑 · 2026-12-22  
在补丁版的 1 组必测进程记录中，CPU 参考和设备输出共比较 73,728 个元素，零超差。含重复比较。此处记录的是功能结果，正式 E2/E3 和性能评估仍待完成。

> 对应 12 月 22 日的补丁和对照。后续试验保留 JIT 也能通过。不能断言 JIT 是根因。请在独立串行进程使用。

## 先核对已有结果

电脑上只需 Git 和 Python 3.10+，克隆后无需联网、模型或显卡。


```bash
git clone https://www.gitlink.org.cn/MXPilot/maca-waveglow-41e7263d.git
cd maca-waveglow-41e7263d
python3 -IB evaluate.py --verify
```


看到 `VERIFIED` 表示文件摘要、测试清单和历史结果一致。查看[结果摘要](results.json)与[逐项记录](EVALUATION.zh-CN.md)。

## 取得上游代码和补丁

[BSD-3-Clause](LICENSE) · [8afb643df59265016af6bd255c7516309d675168](https://github.com/NVIDIA/waveglow/tree/8afb643df59265016af6bd255c7516309d675168) · [补丁](candidate.diff)


```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/NVIDIA/waveglow/tar.gz/8afb643df59265016af6bd255c7516309d675168 -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```


导出命令只写入全新的目录。测试器从相同压缩包单独解压和打补丁，不会读取或覆盖你的工作副本。

## 在 C550 上复跑

测试环境为单张 MetaX C550 切片、MACA 3.10.2.6、PyTorch 2.10.0+metax3.10.2.6 和 Python 3.12。 在已安装沐曦版 PyTorch 的 Linux 环境中执行。用普通用户创建独立环境，保留厂商提供的基础包。


```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```


每组成功会输出 `REPLAY_OK`。依赖文件仅含实测时额外安装的包，基础环境见 [environment.json](environment.json)。

## 补丁涉及的原文件

- [glow.py](https://github.com/NVIDIA/waveglow/blob/8afb643df59265016af6bd255c7516309d675168/glow.py)
