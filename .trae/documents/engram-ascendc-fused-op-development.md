# Engram 融合算子 Ascend C 开发计划

## 摘要

本计划基于 `engram_demo_v1.py` 中定义的 Engram 模块接口，使用 Ascend C 在 cannbot-skills 的 ops-direct-invoke（Kernel 直调）流程下，将 Engram 拆分为多个独立的 Kernel 直调算子进行开发。开发前清理项目内既有 Python 参考实现，最终交付算子实现代码、接口说明文档、编译与运行指南。

---

## 一、当前状态分析

### 1.1 项目现状（已确认）

- **仓库根**：`m:\engram\engram_custom`，已托管在 GitHub `CRDloghorizon/engram_custom`
- **engram_demo_v1.py**：唯一的参考真值源，定义了完整 Engram 接口与逻辑（hash_mapping / MultiHeadEmbedding / ShortConv / Engram.forward）
- **engram_custom/**、**examples/**、**tests/** 下既有 Python 实现文件已被确认存在严重问题，需彻底删除
  - `engram_custom/__init__.py`、`config.py`、`embedding.py`、`engram.py`、`hash_mapping.py`、`short_conv.py`、`tokenizer.py`
  - `engram_custom/ascend/__init__.py`、`engram_custom/ascend/engram_op.py`
  - `examples/run_demo.py`
  - `tests/test_engram.py`
- **保留文件**：`engram_demo_v1.py`、`engram_demo_v1_annotated.py`、`Engram_paper.pdf`、`docs/ascend_op_design.md`、`README.md`、`LICENSE`、`requirements.txt`、`.gitignore`
- **cannbot-skills 位置**：`m:\repo\cannbot-skills`（不在 `../../repo/cannbot-skills` 相对路径下，但实际可访问）
- **cannbot-skills 尚未安装到本项目**：`.trae/` 目录不存在

### 1.2 算子接口契约（来自 engram_demo_v1.py）

```python
# Engram.forward 接口
hidden_states : [B, L, HC_MULT, D]  float32 (Python 参考用 float32)
input_ids     : [B, L]               int64
returns       : [B, L, HC_MULT, D]   float32
```

默认配置（`EngramConfig`/`BackBoneConfig`）：
- `max_ngram_size=3`，`n_embed_per_ngram=512`，`n_head_per_ngram=8`
- `layer_ids=[1, 15]`，`pad_id=2`，`seed=0`，`kernel_size=4`
- `hidden_size=1024`，`hc_mult=4`，`vocab_size=129280`

### 1.3 算子拆分方案（用户确认）

单融合算子拆为 4 个独立的 Kernel 直调算子：

| # | 算子名 | 输入 | 输出 | 对应 demo 逻辑 |
|---|--------|------|------|----------------|
| 1 | `engram_hash` | `input_ids[B,L] int64`, `multipliers[max_ngram] int64`, `moduli[n_ngram,n_head] int64`, `pad_id int64` | `hash_ids[B,L,n_ngram*n_head] int64` | `NgramHashMapping._get_ngram_hashes`（不含 CompressedTokenizer 压缩，压缩在 host 侧预处理） |
| 2 | `engram_gather` | `hash_ids[B,L,H] int64`, `offsets[H] int64`, `embedding_table[total_N, D_head] bf16/fp16` | `embeddings[B,L,E] bf16/fp16`（E = (max_ngram-1)*n_embed_per_ngram） | `MultiHeadEmbedding.forward`（含 offset 偏移与展平） |
| 3 | `engram_gate` | `embeddings[B,L,E]`, `hidden_states[B,L,HC,D]`, `value_proj_w[D,E]`, `value_proj_b[D]`, `key_proj_w[HC,D,E]`, `key_proj_b[HC,D]`, `norm1_w[HC,D]`, `norm2_w[HC,D]` | `gated_value[B,L,HC,D]` | `Engram.forward` 中 key/value 投影 + RMSNorm + gate 计算 |
| 4 | `engram_shortconv` | `gated_value[B,L,HC,D]`, `conv_w[HC*D,1,K]`, `norm_w[HC,D]` | `output[B,L,HC,D]` | `ShortConv.forward`（深度可分离因果卷积 + RMSNorm + SiLU） |

调用顺序：`engram_hash → engram_gather → engram_gate → engram_shortconv`。

**说明**：`CompressedTokenizer`（依赖 HuggingFace transformers）在 host 侧 Python 完成，不在算子内实现。

---

## 二、假设与决策

### 2.1 关键决策

1. **交付形态**：Kernel 直调（`<<<>>>`），不构建 aclnn 接口层。通过 `op_extension/` TORCH_LIBRARY 注册，Python 侧 `torch.ops.npu.engram_*()` 调用。
2. **cannbot 安装方式**：执行 `bash m:\repo\cannbot-skills\plugins-official\ops-direct-invoke\init.sh project trae m:\engram\engram_custom` 安装到本项目 `.trae/` 目录。
3. **算子拆分**：按上表拆为 4 个算子，分别在 `operators/engram_hash/`、`operators/engram_gather/`、`operators/engram_gate/`、`operators/engram_shortconv/` 下独立开发。
4. **数据类型**：embedding/embedded 路径使用 `bfloat16`，hidden/gate 路径使用 `float16`（NPU 950PR 性能优先），hash 路径使用 `int64`。算子接口在文档中说明 dtype 约定。
5. **目标芯片**：`Ascend950PR`（与 docs/ascend_op_design.md 一致）。
6. **保留 engram_demo_v1.py 作为 golden**：用 PyTorch 参考实现生成 golden 数据用于精度对比。

### 2.2 假设

- CANN Toolkit ≥ 9.0.0 已安装并配置好环境变量（`ASCEND_HOME_DIR` 等）
- NPU 设备 Ascend950PR 可用（实际编译运行需要；本计划可在无 NPU 环境下完成代码骨架编写，但 Step 1 环境检查会标记失败）
- cannbot-skills 的 init.sh 在 Windows PowerShell 下可通过 Git Bash 执行；如不行则手动创建 `.trae/` 目录结构并复制 agents/skills

---

## 三、实施步骤

### 步骤 1：清理旧 Python 实现

**操作**：删除以下文件（已确认存在严重实现问题）

```
engram_custom/__init__.py
engram_custom/config.py
engram_custom/embedding.py
engram_custom/engram.py
engram_custom/hash_mapping.py
engram_custom/short_conv.py
engram_custom/tokenizer.py
engram_custom/ascend/__init__.py
engram_custom/ascend/engram_op.py
examples/run_demo.py
tests/test_engram.py
```

**保留**：`engram_custom/`、`examples/`、`tests/` 目录本身（后续可能放入新内容），以及 `engram_demo_v1.py`、`engram_demo_v1_annotated.py`。

删除 `engram_custom/ascend/` 整个子目录（含 `__init__.py` 和 `engram_op.py`）。

### 步骤 2：安装 cannbot-skills 到本项目

**命令**（在 `m:\engram\engram_custom` 下执行，使用 Git Bash）：

```bash
bash m:/repo/cannbot-skills/plugins-official/ops-direct-invoke/init.sh project trae m:/engram/engram_custom
```

**验证**：检查 `.trae/` 目录生成，包含 `skills/`、`agents/`、`cannbot-manifest.json`，项目根出现 `AGENTS.md`。

**降级方案**：若 init.sh 在 Windows 不可用，手动创建 `.trae/skills/`、`.trae/agents/` 并从 `m:\repo\cannbot-skills\plugins-official\ops-direct-invoke\agents\` 复制三个 agent 定义文件（ascendc-kernel-architect.md、ascendc-kernel-developer.md、ascendc-kernel-reviewer.md），并复制 `AGENTS.md` 到项目根。

### 步骤 3：为每个子算子执行 cannbot 工作流

对 4 个算子依次（或并行，但 cannbot 工作流有 Step 顺序门控，建议串行）调用 cannbot 的 ascendc-kernel-architect/developer/reviewer 工作流。每个算子的工作流：

```
Step 1: 环境检查 → Step 2: 设计（DESIGN.md + PLAN.md）→ Step 2.5: 设计串讲 → Step 3: 开发 → Step 4: 审查 → Step 5: 修复循环（如需）→ Step 6: 性能验收 → Step 7: 完成
```

每个算子调用 cannbot 的提示词模板：

```
帮我开发一个 engram_hash 算子，目标芯片 Ascend950PR。
数学定义：对输入 input_ids[B,L] int64，按 max_ngram_size=3 进行 n-gram 滑动窗口，
使用 multipliers[max_ngram] int64 与 token ids 相乘并 XOR 混合，再对 moduli[n_ngram,n_head] int64 取模，
输出 hash_ids[B, L, n_ngram*n_head] int64。pad_id 用于左侧 padding。
参考实现见 m:\engram\engram_custom\engram_demo_v1.py 的 NgramHashMapping._get_ngram_hashes。
shape 主要是 [B=1..32, L=128..4096]。
```

对应修改算子名与数学定义：
- `engram_hash`：见上
- `engram_gather`：多 head 嵌入查表 + offset 偏移 + 展平，参考 `MultiHeadEmbedding.forward`
- `engram_gate`：key/value 线性投影 + RMSNorm + 点积 gate + sigmoid + 门控乘法，参考 `Engram.forward` 中 gates/value 部分
- `engram_shortconv`：深度可分离因果 1D 卷积（groups=HC*D，dilation=max_ngram_size）+ 每 group RMSNorm + SiLU，参考 `ShortConv.forward`

### 步骤 4：算子实现核心逻辑（Ascend C）

每个算子在 `operators/{name}/op_kernel/{name}_kernel.asc` 中实现。关键点：

#### 4.1 engram_hash
- 使用 `DataCopy` 从 GM 拷 input_ids 到 UB
- `shift_k` 通过 `DataCopy` + offset 实现，或在 kernel 内用索引计算
- 乘法与 XOR 用 vector API（`Mul`、`BitwiseXor`）—— 注意 Ascend C 对 int64 支持有限，可能需要降到 int32 或在 host 侧预计算（**待 architect 阶段确认 API 可行性**）
- 取模：若无原生 int64 Mod，使用除法+乘法减法（`Div` + `Mul` + `Sub`）
- Tiling：按 B·L 切分，单 tile 容纳 L 个 token 的 hash 结果

#### 4.2 engram_gather
- `hash_ids + offsets` 在 UB 内完成
- `Gather` 指令或 `DataCopy` with 间接寻址（具体 API 待 architect 确认）
- embedding_table 大（total_N 可能 >6 亿行），按需分页加载到 L1
- 输出 flatten 到 E 维度

#### 4.3 engram_gate
- cube pipe：`embeddings @ key_proj_w`（matmul），`embeddings @ value_proj_w`
- vector pipe：RMSNorm（`ReduceSum` + `Sqrt` + `Mul`）、点积、`Abs` + `Sqrt` + `Sign` + `Sigmoid`
- 4 个 hc 分支串行处理或并行（受 cube pipe 资源约束）
- **难点**：RMSNorm 的 `mean(x²)` reduce 与权重 scale 融合

#### 4.4 engram_shortconv
- 深度可分离卷积：groups = HC*D = 4*1024 = 4096
- 因果卷积：左侧 padding `K-1` 个 dilation 步
- 滑窗累加：在 vector pipe 上用 `DataCopy` + `Axpy` 实现
- 跨 tile 的 tail buffer 复用前一 tile 的尾部数据
- RMSNorm + SiLU 在卷积后融合

### 步骤 5：Host 侧 Tiling 与 CMake

- 每个算子在 `op_host/{name}.asc` 中实现 Tiling 参数计算
- `CMakeLists.txt` 配置目标芯片 `Ascend950PR`
- `run.sh` 提供编译与运行入口

### 步骤 6：PyTorch 直调扩展层

- 在每个算子的 `op_extension/` 下实现 `TORCH_LIBRARY` 注册
- 编译生成 `lib{name}_ops.so`
- Python 侧通过 `torch.ops.load_library` + `torch.ops.npu.{name}` 调用

### 步骤 7：Golden 生成与精度对比

- 在 `tests/` 下新建 Python 脚本，调用 `engram_demo_v1.py` 的对应模块生成 golden 数据
- 每个算子单独对比：`engram_hash` 对比 `NgramHashMapping._get_ngram_hashes`，以此类推
- 端到端对比：4 个算子级联输出 vs `Engram.forward` 输出
- 容差：bf16/fp16 atol=1e-2, rtol=1e-2（hash 算子要求 bit 精确）

### 步骤 8：接口说明文档与编译运行指南

在 `docs/` 下新增：
- `engram_op_interface.md`：4 个算子的接口、输入输出 shape、dtype、attr
- `build_and_run.md`：环境要求、CANN 版本、编译命令、运行示例、Python 调用示例

更新 `README.md`：增加算子使用章节。

---

## 四、最终目录结构（预期）

```
engram_custom/
├── docs/
│   ├── ascend_op_design.md           # 既有
│   ├── engram_op_interface.md        # 新增：接口说明
│   └── build_and_run.md              # 新增：编译运行指南
├── operators/                        # 新增：cannbot 工作目录
│   ├── engram_hash/
│   │   ├── CMakeLists.txt
│   │   ├── run.sh
│   │   ├── op_kernel/
│   │   ├── op_host/
│   │   ├── op_extension/
│   │   └── docs/                     # DESIGN.md, PLAN.md, REVIEW.md
│   ├── engram_gather/                # 同上结构
│   ├── engram_gate/                  # 同上结构
│   └── engram_shortconv/             # 同上结构
├── tests/
│   ├── golden_gen.py                 # 调用 engram_demo_v1.py 生成 golden
│   ├── test_engram_hash.py
│   ├── test_engram_gather.py
│   ├── test_engram_gate.py
│   ├── test_engram_shortconv.py
│   └── test_engram_e2e.py            # 端到端级联对比
├── .trae/                            # 新增：cannbot 安装产物
│   ├── skills/
│   ├── agents/
│   └── cannbot-manifest.json
├── AGENTS.md                         # 新增：cannbot 主 agent 配置
├── engram_demo_v1.py                 # 保留：golden 参考
├── engram_demo_v1_annotated.py       # 保留
├── Engram_paper.pdf                  # 保留
├── README.md                         # 更新
└── ...
```

---

## 五、验证步骤

### 5.1 编译验证
- 每个算子 `bash operators/{name}/run.sh` 编译通过，生成 `.o` 与 `lib{name}_ops.so`

### 5.2 功能验证（精度）
- `python tests/test_engram_hash.py`：hash 结果 bit-exact 对比 demo
- `python tests/test_engram_gather.py`：gather 结果 bf16 容差内对比
- `python tests/test_engram_gate.py`：gate 输出 fp16 容差内对比
- `python tests/test_engram_shortconv.py`：shortconv 输出 fp16 容差内对比
- `python tests/test_engram_e2e.py`：4 算子级联 vs `Engram.forward`，fp16 容差内对比

### 5.3 接口契约验证
- 输入 `hidden_states[B,L,HC_MULT,D]` + `input_ids[B,L]` → 输出 `[B,L,HC_MULT,D]`，shape 与 dtype 与 `engram_demo_v1.py` 一致

### 5.4 文档完整性
- `docs/engram_op_interface.md` 覆盖 4 个算子的全部输入输出
- `docs/build_and_run.md` 提供可复现的编译与运行步骤

---

## 六、风险与缓解

| 风险 | 影响 | 缓解 |
|------|------|------|
| Ascend C 对 int64 vector API 支持有限 | engram_hash 实现受阻 | architect 阶段做 API 可行性验证；备选方案：hash 计算降到 int32 或 host 侧预计算 |
| embedding_table 过大无法全装入 L1 | engram_gather 性能差 | 采用分页加载，仅加载活跃 bucket 行 |
| Windows 下 cannbot init.sh 不可执行 | 无法自动安装 | 手动创建 `.trae/` 结构并复制 agents |
| 无 NPU 环境 | 无法实际编译运行 | 完成代码骨架与文档，标注需 NPU 验证项；用 CPU mock golden 做部分验证 |
| 4 算子级联 launch 开销 | 端到端性能不佳 | 文档中说明可后续融合为单算子（按 docs/ascend_op_design.md 第 3 节） |

---

## 七、执行顺序

1. 步骤 1：清理（5 分钟）
2. 步骤 2：安装 cannbot（5 分钟）
3. 步骤 3-7：对 4 个算子依次走 cannbot 工作流（每个算子：设计→开发→审查→修复→验收）
   - 建议顺序：engram_hash → engram_gather → engram_gate → engram_shortconv（依赖关系）
4. 步骤 8：文档与 README 更新

每个算子内部按 cannbot 的 Step 1-7 严格执行，不跳阶段。
