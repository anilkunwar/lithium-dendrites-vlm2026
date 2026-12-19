# 锂沉积正向 diffusion 代理：完整流程

研究目标：使用已有案例学习 `(参数, 时间) -> eta 形貌的条件分布`，先在验证集筛选，再在未参与训练和筛选的测试集上评估，最后扫描参数并与 MOOSE 和理论对照。它不直接解码浓度、绝对电势或 SEI 化学成分，也不构成因果证明。每个时间独立生成，不是同一真实轨迹。

## 0. 数据与依赖

需要至少 3 个独立案例（实际研究应远多于此），每个案例包含 `params.json` 和 `image_files/eta/eta_t<time>.jpg`。前期只学习 eta，不要求 c/pot/npy。eta JPG 是逐帧自动缩放颜色，若 eta 未覆盖 0 到 1，其解码阈值及形貌指标可能不准。模拟失败/数值异常案例需先排除；此工具不能查验模拟日志。参数 JSON 需要相同数值字段；默认排除 seed。JSON 原始参数和 MOOSE 四舍五入的实际输入可能略有差异。

从项目根目录执行，在已安装 PyTorch 的环境中安装其余依赖：

```bash
python -m pip install -r vision-language-model/param_diffusion/requirements.txt
```

可选 Qwen 需要本地 Ollama 和已安装模型。训练测试不依赖 Qwen。

## 1. 一条命令

```bash
python vision-language-model/deposition_mechanisms/forward_workflow.py \
  --data vision-language-model/data \
  --run vision-language-model/deposition_mechanisms/runs/forward_v1
```

默认：64×64、batch 8、首次 20000 步；验证未通过继续训练 20000 步，最多 2 轮。按案例随机切分，测试集不参与训练及各轮筛选。每次验证生成 16 个样本，最多取每案例 8 个时间点。真实运行可能耗费大量时间、RAM 和 GPU 内存。审查会估算**仅图像张量**的内存下限；实际占用会更高。如估算已超过可用 RAM 的 45%，程序会停止；可以在新 run 中减小 `--size`（必须是 8 的倍数），或在明确机器资源后使用 `--allow-memory-risk`。显存不足可在新 run 中减小 `--batch-size`。

可以设置更长训练、图像大小与样本数：

```bash
python vision-language-model/deposition_mechanisms/forward_workflow.py \
  --data vision-language-model/data \
  --run vision-language-model/deposition_mechanisms/runs/forward_v2 \
  --steps 40000 --extra-steps 20000 --max-rounds 3 \
  --size 64 --batch-size 4 --samples 20 --test-samples 4
```

首次运行必须使用空目录。中断后用**完全相同的命令**重启，可从已保存 checkpoint 和验证摘要继续；如果尚无 checkpoint，只能更换新目录。`--max-rounds` 是本次预先设定的预算；修改设置请用新 run，避免覆盖和混合结果。训练随机种子默认 0。

重要：本工作流当前按单个案例随机划分，不支持按实验家族分组。如果案例包含同一工况的重复种子、反事实家族或高度相关的重复输入，该划分可能泄漏信息，不能宣称完全独立泛化。先构造独立案例集或扩展分组划分再作最终结论。审查工具不会自动识别这些关联。

## 2. 自动逻辑与筛选

1. `data_audit.json` 检查案例、参数和时间；若参数不一致或内存下限过大则停下。
2. 按案例划分训练/验证/测试，训练 `best_model`；依验证集形貌得分选择最佳 checkpoint。
3. 验证集检查：形貌类别一致率 >= 0.9；前沿位置 90% 区间覆盖率 >= 0.8；前沿不后退比例 >= 0.9。这是可调整研究前设定的**操作性初筛**，不是物理定律。由于各时间独立生成，前沿不后退是跨采样统计近似，不是同一生成轨迹。
4. 失败时仅在验证集上继续训练，直到轮数用尽；不通过就停止，不看测试集、不做参数扫描。若仍失败，应检查数据、平直/枝晶比例、时间覆盖、图像解码、计算资源或设置；在新 run 用训练/验证集对比（例如 `--train-args='--morph-weight 0.4'`），不能假设更多步必然有效。
5. 验证通过后，计算一次完整独立测试集。预先设定的默认测试筛选是平均前沿位置误差 <= 0.05（域宽比例），eta IoU >= 0.7。可在**第一次查看测试结果前**用 `--test-max-front-error`、`--test-min-eta-iou` 指定，阈值不是物理标准。测试不通过则停止参数扫描；不能反复用同一测试集调参，应只用训练/验证数据改进，并准备新的未触碰独立测试集做最终确认。
6. 测试通过后执行单参数扫描 (OAT) 以及训练/验证案例的观察趋势比较；默认在训练参数范围内考察 `POT_LEFT Noise sigma width_elements` 中在训练案例确实变化的项。它只自动 recompute 本仓库生成器的派生参数，必须确认数据的生成方程一致；这不是固定其它全部物理系数的独立因果实验。测试案例不会进入此趋势图。默认时间为训练案例终止时间的第 25 百分位，可在运行前指定 `--t-eval TIME_MS`。

默认设置只筛查部分质量指标：测试集前沿误差和 IoU 通过不等于验证了校准、时间轨迹、参数趋势或真实物理机制。`prev_frame` 基线使用了上一真实模拟帧，是拥有额外观测信息的参照，不是参数到形貌代理的同信息基线。

## 3. 看结果

```text
forward_v1/
  data_audit.json                    数据、参数、帧数和内存估算
  training_curves.png                 训练曲线
  split.json                         训练、验证、测试案例与时间
  best_model/                        验证集选出的模型
  workflow/round_1/validation/       验证图、summary.json、report.md
  workflow/round_1/decision.json     该轮是否通过和原因
  workflow/round_2/validation/       如发生续训
  workflow/test/summary.json         仅验证通过后生成
  workflow/parameter_effects/        仅验证和测试筛选均通过后生成
  workflow_final.json                结束状态和下一步
  workflow_logs/                     分阶段日志
```

查看总状态：

```bash
cat vision-language-model/deposition_mechanisms/runs/forward_v1/workflow_final.json
```

- `validation_not_passed`：看各轮 `validation/report.md` 和 `decision.json`，先在验证集上优化。
- `test_not_passed`：看 `workflow/test/summary.json`；测试集只用于最终评估，修改模型后需要新独立测试集。
- `validation_passed_test_and_exploration_completed`：依次看独立测试 `summary.json` 和 `parameter_effects/report.md`。扫描只是候选规律，不是事实验证。
- `no_varying_effect_parameters`：默认扫描参数缺失或在训练集不变；检查审查结果并在新 run 显式指定 `--effect-params ...`。

对每个候选规律，检查随机样本间波动、数据覆盖、生成器派生参数耦合、模拟失败筛选和实验家族偏差。选择代表性条件，与留出的 MOOSE 数据或新模拟比较，之后再与匹配边界条件的线性稳定性等理论对照。对大幅外推、理论假设不一致、单一噪声种子或时间之外的结论不应直接采用。

## 4. 可选 Qwen 解释

在**首次运行**时增加 `--qwen-model YOUR_OLLAMA_MODEL`，流程在参数影响研究环节调用现有 Qwen 接口生成辅助解释，需本地 Ollama 可用。Qwen 的文本只是待检验假设，不决定通过或实际物理因果。训练和数值评价不需要 Qwen。首次运行参数与断点恢复参数必须一致。

## 5. 已完成工作流后的形貌分组和电位匹配检查

```bash
python vision-language-model/deposition_mechanisms/inspect_forward_results.py \
  --run vision-language-model/deposition_mechanisms/runs/forward_v1 \
  --data vision-language-model/data \
  --output vision-language-model/deposition_mechanisms/runs/forward_v1/diagnostics
```

读取已保存的测试结果、原始 eta JPG、参数扫描和训练/验证案例；不训练、不生成图像。`summary.json` 按参考 JPG 的 uniform/transitional/dendritic 标签统计测试误差，先在每案例内平均再对案例等权，列出每组帧数和案例数；一个案例的不同时刻可能属于不同组。分类依赖当前颜色解码、阈值和图像分辨率，应作敏感性检查。

`effect_scan_voltage` 给出已计算的电位扫描数值。`voltage_candidate_pairs.csv` 在训练和验证案例中寻找电位不同、其他可用独立参数接近且实际时间相近的已有模拟对，给出前沿和起伏差值；默认每个其他参数的标准化差距 ≤0.1、电位差 ≥范围的 0.2，时间差 ≤扫描时间的 5%。可用 `--max-other-range`、`--min-voltage-range` 和 `--time-tolerance-ms` 调整。它默认最多输出 200 对，案例可以重复，不能将对数当成独立样本数。没有足够配对时如实返回 0；参数匹配只覆盖可用的 `Noise`、`sigma`、`width_elements`，派生的 `L1o` 和噪声种子等仍会变化，因而不是严格受控对照，不能证明因果关系。报告中的观察值未使用测试案例；测试分组结果是描述模型泛化的最终测试，应避免用其反复调参。

## 6. 仅在验证集比较改进方案

`--validation-only` 会在训练和验证后停止，既不计算测试指标，也不运行参数扫描。例如，将默认形貌损失权重由 0.2 提高到 0.4 作为**待检验的候选**（不保证改善）：

```bash
python vision-language-model/deposition_mechanisms/forward_workflow.py \
  --data vision-language-model/data \
  --run vision-language-model/deposition_mechanisms/runs/forward_morph04 \
  --validation-only --train-args='--morph-weight 0.4'
```

使用与基线相同的数据、随机种子、图像大小、验证样本数和时间采样设置。比较两个模型实际需要使用的验证轮次（示例都是 round_1；候选若续训需要改成 round_2）：

```bash
python vision-language-model/deposition_mechanisms/compare_validation.py \
  --baseline vision-language-model/deposition_mechanisms/runs/forward_v1/workflow/round_1/validation \
  --candidate vision-language-model/deposition_mechanisms/runs/forward_morph04/workflow/round_1/validation \
  --output vision-language-model/deposition_mechanisms/runs/validation_comparison
```

它要求验证案例、时间和参考类别完全一致；以案例等权，按参考类别比较前沿位置误差、幅值误差和类别准确率，并给出案例级 bootstrap 区间。相同案例的不同时刻可属于不同类别。多次基于验证集选择模型会产生乐观偏差；模型最终确定后需使用新的、按实验家族独立划分的测试集。当前优化流程不会自动创建新测试集。

电位匹配检查可以不读取测试评估结果：

```bash
python vision-language-model/deposition_mechanisms/inspect_forward_results.py \
  --run vision-language-model/deposition_mechanisms/runs/forward_v1 \
  --data vision-language-model/data \
  --output vision-language-model/deposition_mechanisms/runs/forward_v1/voltage_100ms \
  --voltage-only --time-tolerance-ms 100
```

更新后的时间条件同时要求两个案例分别距原扫描目标时间不超过 100 ms，且彼此时间差不超过 100 ms；因此有可能没有符合条件的案例对。`summary.json` 的统计使用全部匹配对，CSV 只输出最接近的前 200 对；同一案例可重复出现，这些对不是独立样本。与旧版只限制两个案例彼此时间差的结果不可直接等同。

## 7. 同等训练预算的形貌权重对照

如果 `forward_morph04` 在第 2 轮结束（默认 20000 + 20000 步），要比较默认权重 0.2，使用同样的两阶段训练预算，并强制至少完成两轮（不会触碰测试集）：

```bash
python vision-language-model/deposition_mechanisms/forward_workflow.py \
  --data vision-language-model/data \
  --run vision-language-model/deposition_mechanisms/runs/forward_morph02_40k \
  --min-rounds 2 --max-rounds 2 --validation-only \
  --train-args='--morph-weight 0.2'
```

然后用验证集比较，先确认两次训练使用相同数据、种子、`--steps`、`--extra-steps`、大小和验证设置：

```bash
python vision-language-model/deposition_mechanisms/compare_validation.py \
  --baseline vision-language-model/deposition_mechanisms/runs/forward_morph02_40k/workflow/round_2/validation \
  --candidate vision-language-model/deposition_mechanisms/runs/forward_morph04/workflow/round_2/validation \
  --output vision-language-model/deposition_mechanisms/runs/morph_weight_matched_comparison
```

工作流根据验证分数保存 best_model，完成相同训练预算不保证两次选中的 checkpoint 都是最后一步；这项比较考察同等预算下的验证集选模结果。仅单个随机种子也不能分离全部训练随机性。若第 2 轮未通过初筛，仍可使用其验证报告与同一验证集对比，但不能宣称通过筛选。真正的最终评估需要新的、按实验家族独立划分的测试数据。

## 8. 选定权重后的电位探索和过渡形貌检查

以下仅使用训练/验证案例和既有模型，保留测试集。首先研究在训练范围内改变 `POT_LEFT` 对生成形貌的影响（其他独立参数设为训练中位数；派生参数依项目生成器重算）：

```bash
python vision-language-model/param_diffusion/effect_study.py \
  --run vision-language-model/deposition_mechanisms/runs/forward_morph02_40k \
  --data vision-language-model/data \
  --output vision-language-model/deposition_mechanisms/runs/forward_morph02_40k/voltage_study \
  --params POT_LEFT --parts oat data --data-roles train val \
  --samples 16 --steps 50
```

先确认输出目录是新目录；该脚本会覆盖同名结果。结果包括 `report.md`、`summary.json`、`results.json` 和相关图。默认时间为训练案例末时刻的第 25 百分位，不保证所有案例都有对应时刻；检查报告中的终止比例及实际选帧。单基准 OAT 不能证明在其他参数条件下趋势一致；通过 `--base-case TRAIN_CASE`、不同基准和时间重新检验。`surrogate_resolved` 只是该程序的经验性判据，不是统计显著性或物理验证。正负电位方向和参数派生关系按实际输入文件检查。

然后分析同一模型验证集的过渡帧如何被分类（验证结果一般在 round_2；实际以 workflow_final.json 为准）：

```bash
python vision-language-model/deposition_mechanisms/inspect_transition.py \
  --validation vision-language-model/deposition_mechanisms/runs/forward_morph02_40k/workflow/round_2/validation \
  --output vision-language-model/deposition_mechanisms/runs/forward_morph02_40k/transition_diagnostics
```

`summary.json` 与 `transitional_frames.csv` 描述过渡类被预测为 uniform、transitional、dendritic 的次数，以及各组的前沿和起伏幅度误差。逐帧计数不是独立案例数，不直接说明误分类原因。每个案例可贡献多帧；类别是阈值规则，且 JPG eta 的每帧色标可能变化。

可在电位扫描命令中添加 `--qwen --qwen-model YOUR_MODEL --lang Chinese`，让本地 Ollama 根据数值汇总起草假设；此环节传给 Qwen 的是文本摘要，而不是图像，不应声称进行了 VLM 图像推理。草稿不证明机制。要获得真实实验/模拟依据，仍需匹配电位之外的参数、时间、随机种子和派生 mobility，并结合适用理论或新的受控模拟。

## 9. 电位趋势稳健性：多个基准和时间

```bash
python vision-language-model/deposition_mechanisms/voltage_robustness.py \
  --run vision-language-model/deposition_mechanisms/runs/forward_morph02_40k \
  --data vision-language-model/data \
  --output vision-language-model/deposition_mechanisms/runs/forward_morph02_40k/voltage_robustness
```

默认从训练集选择 Noise 位于低、中、高分位的三个案例作为基准，用训练案例终止时间的第 10、第 25 百分位作为两个时间；每组在整个训练电位范围取 21 个点、每点生成 16 个样本。其余独立条件保持对应案例的值，派生参数按现有生成器联动。`plan.json` 记录具体条件，`summary.json` 汇总每组效应和已有 MOOSE 相关性，各子目录有详细报告和曲线。候选基准按 Noise 选择并不代表覆盖所有其他参数的交互；应检查实际参数。MOOSE 对照使用 train/val 在目标时间最近的已保存帧，没有自动限制时间差，必须检查 `results.json` 的实际时间和提前终止造成的选择偏差。

先加 `--dry-run` 可以打印计划而不写入；`--base-cases CASE ...` 和 `--times T ...` 可指定其他训练案例和时间。输出目录须为空；失败后已完成输出保留，脚本目前不支持断点继续。21 个点为全范围均匀采样，不是只对 −0.30～−0.34 V 局部加密，也不能定义精确临界电位。模型趋势与关联、样本波动、时间外推和派生参数耦合必须分别报告，不应视作因果或理论验证。
