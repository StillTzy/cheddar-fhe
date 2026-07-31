# Routing CMP 精度搜索：当前状态

## 一句话结论

扩大数据后，all-high CMP 的模型精度点估计略好于当前 baseline，但提升没有
统计显著性，真实 CKKS routing 延迟增加 82.6%。因此代码库继续默认使用
baseline `15 -> 15 -> boot -> 27`；all-high 仅作为显式实验配置保留。

所有 CMP 掉点都相对于同一批样本上的 exact balanced routing 计算。负载均衡
本身相对原始 Qwen 的掉点不计入 CMP。

## 实验规模

- 模型：`Qwen/Qwen1.5-MoE-A2.7B`，固定 revision
  `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`。
- 数据集：OpenBookQA、ARC-Challenge、PIQA、WinoGrande。
- 每个数据集：512 calibration、128 validation、128 held-out test。
- 合计：3,072 条；模型级 validation/test 各 512 条。
- 真实 router trace：24 层、60 experts、1,237 个完整 G128 group。
- 搜索使用 96 个 calibration 和 96 个 validation stress cases，覆盖四个数据集
  和 24 层；held-out test 不参与候选生成或选择。

## 模型精度

| Split | Exact balanced | Baseline | All-high | All-high 相对 baseline |
|---|---:|---:|---:|---:|
| Validation | 75.000% | 70.508% | 71.484% | +0.977 pp |
| Held-out test | 78.516% | 69.336% | 72.070% | +2.734 pp |

all-high 相对 baseline 的提升尚不显著：validation McNemar `p=0.682`，held-out
test `p=0.189`。held-out 上 all-high 距 exact balanced 仍有 6.445 个百分点。
WinoGrande 是主要负向数据集。

baseline 和 all-high 的 Lee 输入保证均为 `epsilon=2^-9`。baseline robust
comparison precision 为 13.90 bits，all-high 为 16.00 bits。all-high 提高了
transition 外的输出精度，但没有真正提高输入 margin 分辨率，因此收益有限。

## CKKS 性能

性能使用空闲 A800、E64/K4/G128/U16 测量。它与 Qwen E60/U17 的 CMP 调用数
相同，但仍只是 latency/numerical proxy。每个有效配置使用 3 个独立进程/密钥/
噪声，每进程 1 warmup + 3 measured。

| 配置 | 跨进程中位延迟 | Cheddar boot proxy | 结果 |
|---|---:|---:|---|
| Baseline | 4.574877 s | 42 | 3/3 通过 |
| All-high | 8.355683 s | 102 | 3/3 通过 |

all-high 延迟增加 3.780806 s，即 82.643%。最终 all-high 的 ET pair 和 GT
indicator 在 degree-27 后各追加一次 boot，使 rank/scored mask 保留在 level
6/5，可继续接 Dispatch/Combine。`one_boot_mid` 虽然单进程中位延迟为
4.959348 s，但出现 49 个 support mismatch 和 50 个 dominant-row violation，
属于 CKKS-invalid control。

## 代码默认值

- 不传 `--cmp-config`：四个 CMP site 都使用 baseline，行为与原默认配置一致。
- 传 `--cmp-config FILE`：才启用 site-specific polynomial 和动态 boot placement。
- 模型搜索结果和 all-high 配置不会自动覆盖运行时默认值。

## 当前边界

- Cheddar 尚未实现 Qwen `E60/U17` 的第 17 个 rank-row packing；E64/U16 不能
  称为完整 Qwen encrypted routing。
- 当前样本来自官方 train split 内的确定性 calibration/validation/test 划分，
  不是官方 benchmark test split。
- all-high 精度提升未达到统计显著，且代价接近两倍 routing 时间，所以当前没有
  足够证据替换 baseline 默认值。
