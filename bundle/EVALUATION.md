# WaveGlow · Evaluation

[简体中文](README.zh-CN.md) · [English](README.md) · [Evaluation](EVALUATION.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

## Inputs and checks

The following scripts generate inputs from fixed seeds. The table shows the initial seed for each process. Follow the JSON links for individual seeds and tensor statistics.

[case.py](tests/case.py) · [verify.py](tests/verify.py) · [test-suite.json](test-suite.json)

Device outputs must use visible device 0 and references must be on CPU. Require matching nonempty shapes and finite values. The per-element bound is `1e-4 + 1e-3 × abs(CPU)`. Exact fields require equality.

Stock and import-only controls must reproduce the recorded gap. A met criterion can be an expected failure. A dash indicates no numerical comparison.

|Case|Variant|Seed|Exit|Elements|Max absolute error|Criterion|
|---|---|---:|---:|---:|---:|---|
|[stock](records/stock.json)|stock|231219|1|0|—|Met|
|[patched](records/patched.json)|candidate|231219|0|73,728|1.232e-06|Met|

## Run one case

Follow the [setup steps](README.md) first. This command replays a single candidate case.


```bash
python3 -IB evaluate.py --run --archive upstream.tar.gz --case patched
```


## Troubleshooting

- If the archive digest differs, check the commit and archive source. Preserve the recorded hashes.
- Use an environment with one assigned visible GPU.
- If imports fail, check virtual environment activation and the vendor image. Keep the MetaX build of PyTorch installed.

## Evidence limits

Replays the December 22 patch. Later tests also passed with JIT enabled. The root cause is unresolved. Use a dedicated serial worker. Counts include repeated comparisons. Formal E2/E3 qualification and performance evaluation remain open.

The replay supports a non-root account. Harness hashes, exit codes and numerical observations come from the local run. Structured records and log hashes omit host-specific paths.

Value assessment · 67.50/100 · 3/3/3/2/2 · workload, MACA gap, contribution, reuse, maintainability.
