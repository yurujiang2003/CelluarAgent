# Self-Evolving Agent Architecture v2

> Skill is All You Need — 一种以分层 Skill 文件为唯一进化介质的自适应单 Agent 框架。

---

## 1. Philosophy

### 1.1 核心论点

**Skill 文件是 agent 智能的唯一载体。**

所有认知能力、所有领域知识、所有学习成果，都编码为 markdown skill 文件。学习即 skill 进化，适应即 skill 选择，成长即 skill 积累。

这不是一个工程妥协，而是一个有解释力的理论立场：

- 在生物学中，DNA 是遗传信息的唯一物理载体——所有表型都源于基因组。
- 在本系统中，skill 文件是 agent 能力的唯一物理载体——所有行为都源于 skill library。
- 进化不修改模型权重（等价于不修改物理化学定律），只修改 skill 文件（等价于只修改基因组）。

没有隐藏的状态，没有额外的数据库，没有模型权重更新。agent 学到的一切，都以 markdown 文件的形式可读、可审计、可迁移地存在。

### 1.2 两条设计原则

| 原则 | 含义 | 对立面 |
|------|------|--------|
| **单 Agent，多 Skill** | 不通过增加 agent 数量来增加能力，而是通过进化 skill library | 多 agent 系统的协调开销和 token 冗余 |
| **定向进化，非随机试错** | SWDV 认知框架提供结构化失败归因，让进化知道"往哪个方向长" | 无归因的 prompt 级随机改写 |

### 1.3 与已有工作的定位

| 已有工作 | 进化对象 | 本框架的区别 |
|----------|----------|-------------|
| Voyager | 可执行代码 skill | 我们的 skill 是认知协议（更高抽象层级，更可迁移） |
| EvoSkill | Skill 文件（无认知结构） | 我们用 SWDV 让进化有方向性，从随机突变到定向适应 |
| AlphaEvolve / GEPA | Prompt / 代码 | 我们在 skill 级别进化（更结构化、更可解释、更可迁移） |
| ReAct / OODA agents | 不进化，单次执行 | 我们用认知框架同时改善执行质量和跨 episode 进化 |

### 1.4 生物学隐喻总览

| 生物学概念 | 系统对应 | 功能 |
|-----------|---------|------|
| 基因组 (Genome) | 整个 skill library | agent 全部可遗传信息的集合 |
| 基因组调控区 | `soul.md` | 控制所有基因如何被表达 |
| 管家基因 | `cognitive/*.md` | 所有细胞都需要的基础功能基因 |
| 组织特异性基因 | `skills/*/SKILL.md` | 只在特定环境下表达的功能基因 |
| 染色体结构 | SWDV 四维分类 | 组织基因的框架，让进化有方向 |
| 基因表达 | `load_skill()` | 基因不是一直表达的，只在需要时被转录 |
| 分化 | 创建新 learned skill | 环境压力驱动新能力的产生 |
| 突变 | 修改已有 skill 内容 | 基于反馈的受控微调 |
| 凋亡 | 删除无贡献 skill | 无用基因被清除，释放资源 |
| 自然选择 | 验证集筛选 | 只保留在真实表现上有正收益的变化 |
| 表观遗传 | 同一 library，不同加载模式 | 基因不变，表达模式因环境不同而不同 |

---

## 2. The Layered Skill Genome

所有 markdown 文件统一视为"广义 Skill"，按**持久性、加载方式、突变速率**分为三层。三层是基因组的不同区域，不是不同类型的东西。

### 2.1 Layer 0: Soul（基因组调控区）

```
文件: soul.md（单一文件）
```

**内容**——三件事，且仅三件事：

1. **Agent 身份**：你是什么（一个自适应问题求解者）
2. **SWDV 认知纪律**：你怎么思考（四阶段认知检查清单）
3. **Skill 使用规则**：你怎么使用你的能力（何时加载、如何组合）

**内容边界**：不包含任何具体策略、领域知识、工具用法。只包含"关于如何认知"的元规则。

**取用**：**始终注入** system prompt，每次 LLM 调用都可见（~500-800 tokens）。

**进化**：最慢。仅在跨环境的长期证据积累后才修改。类比：基因组调控网络的进化在地质时间尺度上发生。

### 2.2 Layer 1: Cognitive Skills（管家基因）

```
文件: cognitive/sense/SKILL.md
      cognitive/world-model/SKILL.md
      cognitive/decide/SKILL.md
      cognitive/value/SKILL.md
（固定 4 个，对应 SWDV 四维）
```

**内容**——每个文件包含该认知阶段的**通用方法论**：

| 文件 | 内容 |
|------|------|
| `sense/SKILL.md` | 如何系统性地观察：检查环境状态、可用动作、约束条件、异常信号 |
| `world-model/SKILL.md` | 如何形成和检验假设：多假设并行、置信度评估、反例检查 |
| `decide/SKILL.md` | 如何规划和选择行动：目标分解、风险评估、回退策略 |
| `value/SKILL.md` | 如何结构化反思：每个 SWDV 阶段的表现评估、skill 使用效果、能力缺口识别 |

**内容边界**：只有方法论（HOW），不包含领域知识（WHAT）。例如 `sense/SKILL.md` 教"如何观察"，但不教"观察表格时注意脚注"。

**取用**：**按需加载**。system prompt 中只注入名称和摘要（~100 tokens/skill）；agent 在进入对应认知阶段时主动 `load_skill`。

**进化**：慢速。跨多个 episode 积累证据后修改。方式仅限**修改**——认知 skill 不新建、不删除，因为 SWDV 四维是固定的。

### 2.3 Layer 2: Learned Skills（组织特异性基因）

```
文件: skills/*/SKILL.md（初始为空，由进化产生）
```

**内容**——特定环境/任务类型下的**具体能力**：

- 具体的操作规程（如"从 Treasury 表格提取数据时的验证流程"）
- 具体的策略（如"搜索型任务中的穷尽搜索协议"）
- 具体的模式识别（如"SWE-bench 中常见的 off-by-one 错误模式"）

**内容边界**：必须是 cognitive skill 里没有的、特定于某类情境的知识。

**取用**：**按需加载**。system prompt 中只注入名称 + 描述 + 标签；agent 根据任务相关性决定是否加载。

**SWDV Phase Tag**：每个 learned skill 在 metadata 中携带 `phase` 字段（可选值：`sense`、`world-model`、`decide`、`value`，可多选），用于检索定向和进化定向。

**进化**：最快。三种操作全部支持：

| 操作 | 生物学类比 | 触发条件 |
|------|-----------|---------|
| **新建** | 分化 | 反思中反复出现同类 capability_gap |
| **修改** | 突变 | skill 被加载但效果不佳 |
| **删除** | 凋亡 | skill 长期未被激活，或激活后无正向边际贡献 |

### 2.4 三层内容不重叠的保证

三层之间用一条简单规则保证不重叠：

- **Soul** 只回答 **WHY**（为什么这样思考）
- **Cognitive** 只回答 **HOW**（怎么执行某个认知阶段，通用方法）
- **Learned** 只回答 **WHAT**（在具体场景下做什么，具体知识）

判定准则：如果一段知识能跨环境使用 → 属于 Soul 或 Cognitive；如果只在特定环境下有用 → 属于 Learned。

### 2.5 取用规则总览

```
System Prompt 构成（每次 LLM 调用）：
┌──────────────────────────────────────────────┐
│  [soul.md 全文]                               │  ← 始终加载，~500-800 tokens
│                                               │
│  Available cognitive skills:                  │  ← Layer 1 摘要
│    - sense: 系统性观察方法论                    │
│    - world-model: 假设形成与检验方法论           │    ~400 tokens total
│    - decide: 行动规划与选择方法论               │
│    - value: 结构化反思方法论                    │
│                                               │
│  Available learned skills:                    │  ← Layer 2 摘要
│    - table-extraction [sense]: ...            │
│    - search-persistence [decide]: ...         │    ~100 tokens/skill
│    - ...                                      │
└──────────────────────────────────────────────┘

Agent 在执行过程中通过 load_skill("skill-name") 按需加载完整内容。
```

---

## 3. SWDV as Cognitive Discipline

### 3.1 不是工作流，不是输出格式

SWDV（Sense, World-model, Decide, Value）**不是**一个刚性 pipeline，**不是**一种输出标签格式。它是一种**内化的认知纪律**——agent 内化的思维习惯，而不是外化的输出约束。

**不采用 ReAct 式的显式标签**（如 `<sense>...</sense>`）。理由：

1. **OODA 先例**：军事 OODA 循环（Observe-Orient-Decide-Act）是被设计为内化认知纪律的经典案例。Boyd 明确设计了多条反馈回路，允许阶段间自由跳转。训练有素的操作者不标注"我现在在 Orient 阶段"，而是自然遵循认知节律。SWDV 服务于相同角色。

2. **与 tool use 无冲突**：现代 agent 框架使用自然语言推理 + tool call。tool call 自然发生在 Decide/Execute 阶段，不需要额外包装。强制标签会与 tool_use 的 JSON schema 产生冲突。

3. **认知质量 > 输出格式**：agent 的输出质量来自于是否系统性地思考，而不是是否标注了思考类别。soul.md 通过认知纪律影响思维过程，而不是输出格式。

4. **灵活性**：不同任务需要不同的认知比重。简单任务可能只需 S→D；复杂任务可能需要多轮 S↔W 迭代。刚性 pipeline 无法适应这种差异。

### 3.2 SWDV 的三重作用

SWDV 在系统中承担三个层次的作用，对应三个时间尺度：

```
时间尺度          作用              SWDV 如何参与
─────────────    ──────────────    ────────────────────────────────────
单步（秒级）      认知纪律          soul.md 让 agent 倾向于按 S→W→D→V
                                  的节律思考，但允许跳转、迭代、省略

单 episode（分钟级）归因框架         episode 结束后，agent 用 value.md
                                  按 SWDV 四维分析本轮表现

跨 episode（小时级）进化罗盘         进化引擎根据 SWDV 归因，定向
                                  创建/修改对应 phase 的 skill
```

**SWDV 标签唯一被显式使用的地方是反思（Reflection）中，不在执行中。** 这是关键的设计选择——执行时自由发挥，反思时结构化归因。

### 3.3 为什么"内化纪律"能稳定激发 agent 潜力

- **与 LLM 原生能力兼容**：现代 LLM 已具备 CoT 推理能力。SWDV 是给它一个更结构化的思维框架，而不是替换它的推理方式。
- **上下文效率**：不需要每步都加载全部 4 个 cognitive skill。agent 按需加载当前最需要的。
- **可进化**：如果 SWDV 是 pipeline，修改它意味着修改系统架构。如果 SWDV 是认知纪律（写在 soul.md 里），修改它只是编辑一个文件。

### 3.4 Cognitive 与 Learned Skill 的关系

Learned skill 通过 **phase tag** 与 SWDV 关联，但**不是** cognitive skill 的子模块。关系是：

- `cognitive/sense/SKILL.md` 说："观察时，检查环境状态、可用动作、约束条件、异常信号"
- `skills/table-extraction/SKILL.md`（tagged: sense）说："观察 Treasury 表格时，注意脚注、跨页合并、单位变化"

Cognitive 提供**通用方法论骨架**，Learned 提供**特定场景的血肉**。Agent 在 Sense 阶段可能同时加载 `cognitive/sense/SKILL.md` 和若干 sense-tagged learned skills。

**Phase tag 的价值**（随 skill library 增长而递增）：

| 优势 | 说明 |
|------|------|
| 检索效率 | agent 进入 Sense 阶段时，只需从 sense-tagged skills 中选择 |
| 定向进化 | 失败归因到 "World-Model 推理错误" → 进化引擎只在 world-model-tagged skills 中搜索/创建 |
| 能力诊断 | 检测 "Sense 维度有 8 个 skills，World-Model 维度只有 1 个 → 推理能力缺口" |
| 冲突检测 | 同 phase 内的 skills 更可能互补或冲突，标签让冲突检测成为可能 |

---

## 4. Runtime

### 4.1 系统即 Agent

运行时就是一个标准的单 agent loop，和 Claude Code 或 Codex 没有本质区别。区别在于它携带了一个可进化的 skill library。

```
┌────────────────────────────────────────────────────────┐
│                      Agent Runtime                      │
│                                                         │
│  System Prompt:                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  soul.md (always loaded)                         │   │
│  │  + cognitive skill summaries (Layer 1 metadata)  │   │
│  │  + learned skill summaries (Layer 2 metadata)    │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  Tools:                                                 │
│  ┌─────────────────────────────────────────────────┐   │
│  │  load_skill(name)  ← 按需加载 skill 完整内容     │   │
│  │  + 环境提供的工具集 (read, write, bash, step...) │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  Agent Loop:                                            │
│  ┌─────────────────────────────────────────────────┐   │
│  │  while not done:                                 │   │
│  │    response = LLM(system_prompt, messages, tools)│   │
│  │    if tool_call: execute and append result       │   │
│  │    if text: append to conversation               │   │
│  │    if stop: break                                │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
└────────────────────────────────────────────────────────┘
```

### 4.2 Skill Loading 机制

采用两层注入模式：

**Layer 1（始终可见，低开销）**：所有 skill 的名称 + 描述 + 标签，注入 system prompt。每个 skill 占约 100 tokens。agent 知道自己"有哪些能力可用"。

**Layer 2（按需加载，完整内容）**：agent 调用 `load_skill("skill-name")` 时，完整 skill body 作为 tool_result 注入上下文。agent 获得该 skill 的详细指导。

这就是**基因表达**：基因（skill 文件）一直存在于基因组中，但只在环境信号触发时才被转录（加载进上下文）。

### 4.3 一次 Episode 的典型执行流程

以下是 agent 处理一个任务时的**典型**（非强制）流程：

```
1. Agent 收到任务（环境输入）

2. Soul.md 中的 SWDV 纪律引导 agent 倾向于先观察
   → Agent 可能加载 cognitive/sense/SKILL.md
   → Agent 可能加载相关的 sense-tagged learned skills
   → Agent 观察环境，提取关键信息

3. Agent 形成对任务的理解和假设
   → 可能加载 cognitive/world-model/SKILL.md
   → 可能加载 world-model-tagged learned skills

4. Agent 规划行动
   → 可能加载 cognitive/decide/SKILL.md
   → 可能加载 decide-tagged learned skills
   → Agent 执行工具调用（环境交互）

5. Agent 观察执行结果，可能回到步骤 2-4 迭代

6. Episode 结束后，进入 Reflection 阶段（参见第 5 章）
```

注意"可能"一词：agent 不是被强制按这个顺序执行。soul.md 提供倾向性，agent 根据实际情况灵活调整。简单任务可能跳过 World-Model 直接行动；复杂任务可能在 Sense 和 World-Model 之间反复迭代。

---

## 5. The Evolution Cycle

### 5.1 大道至简：Reflect → Propose → Test

进化机制只有 3 步：

```
 Episode 执行
      │
      ▼
┌──────────────┐
│ 1. Reflect   │  每个 episode 后必做
│   结构化反思  │  使用 cognitive/value/SKILL.md
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   反思累积    │  每 K 个 episode 触发进化
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ 2. Propose   │  进化引擎分析反思模式
│  提出 1 个    │  提出 1 个 skill 变更
│  skill 变更   │  （新建 / 修改 / 删除）
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ 3. Test      │  在验证集或试用期中检验
│  验证变更     │  只保留有真实收益的变更
└──────┬───────┘
       │
       ├──── 有效 → 保留变更，进入下一轮
       │
       └──── 无效 → 撤销变更，进入下一轮
```

### 5.2 Step 1: Reflect

**每个 episode 结束后必做，无论成功或失败。**

Agent 使用 `cognitive/value/SKILL.md` 的方法论，产出一份结构化反思：

```yaml
episode_id: 42
outcome: 0.7                    # 外部信号优先，自评兜底
outcome_source: external        # external | execution | self_assessed

swdv_attribution:
  sense: "遗漏了表格脚注中的汇率调整说明"
  world_model: "假设正确，置信度合理"
  decide: "行动规划合理，但第 3 步可以更高效"
  value: null                   # 本维度由进化引擎的元反馈校准

skills_loaded: [table-extraction, search-persistence]
skills_helpful: [table-extraction]
skills_unhelpful: [search-persistence]

capability_gap: "需要脚注解析能力"
```

**反思是周期性的，不是事件驱动的。** 这解决了"没有明确失败信号"的问题——反思不需要失败才能发生。即使 episode 成功，反思也能识别"虽然成功了，但 Sense 阶段有遗漏，下次可能因此失败"。

### 5.3 Step 2: Propose

每 K 个 episode 后，进化引擎（一次独立的 LLM 调用）读取最近 K 份反思，寻找模式：

| 模式 | 进化操作 |
|------|---------|
| 某 SWDV 维度的归因反复出现同类问题 | 在对应 phase 创建新 skill（**分化**） |
| 某 skill 被加载但反复标记为 unhelpful | 修改该 skill（**突变**）或删除（**凋亡**） |
| 某 skill 从未被加载 | 候选删除（**凋亡**） |
| 某 capability_gap 反复出现 | 创建对应 skill（**分化**） |
| 某 cognitive skill 的方法论反复被归因为不足 | 修改该 cognitive skill（**慢速突变**） |

**每次只提出 1 个变更。** 这保证了：
- 变更可归因（效果变好/变差，可以明确归因到这个变更）
- 变更可回滚
- 不会因为多个变更互相干扰而难以判断

### 5.4 Step 3: Test

两种模式，取决于环境：

**有验证集时**：在 held-out validation set 上跑变更前后的版本，只保留有统计显著提升的变更。这是最可靠的选择信号。

**无验证集时**：变更进入"试用期"（probation），在接下来的 N 个 episode 中观察反思质量和 outcome 是否改善。N 个 episode 后根据累积证据决定保留或撤销。

### 5.5 Outcome 信号优先级

从强到弱：

| 优先级 | 信号来源 | 示例 | 可信度 |
|--------|---------|------|--------|
| 1 | 外部定量信号 | benchmark 分数、测试通过率、reward | 最高 |
| 2 | 外部定性信号 | 任务是否完成、用户反馈 | 高 |
| 3 | 执行信号 | 工具调用成功/失败、错误、超时 | 中 |
| 4 | 自评信号 | agent 对自身表现的置信度 | 低（权重折半） |

核心原则：**永远优先使用可获得的最外部的信号。**

### 5.6 Value 的自校准

`cognitive/value/SKILL.md` 的进化信号来自进化引擎的**元反馈**：

- 如果基于 V 的归因所做的 skill 变更**一直没有效果** → V 的归因可能不准确 → 修改 `value/SKILL.md`
- 如果 V 的 outcome 预估与实际 outcome **持续偏差大** → V 的校准有问题 → 修改 `value/SKILL.md`

这形成一个自然的闭环：

```
V 产生归因 → 归因驱动 skill 变更 → 变更效果检验归因质量 → 反过来修正 V
```

### 5.7 完整进化时间线示例

```
环境：SWE-bench（修复 GitHub issue）
工具：read_file, write_file, bash, test

═══ Episode 1-5: 基线探索 ══════════════════════════════════

  Agent 仅使用 soul.md + 4 个 cognitive skills
  Skill library: (empty)

  Episode 1: 修复成功。反思："顺利，无明显缺口。"
  Episode 2: 修复失败。反思：
    sense: "未能定位到 bug 所在的文件"
    capability_gap: "需要代码库导航策略"
  Episode 3-5: 类似反思累积...

═══ 进化轮 1（K=5 后触发）═════════════════════════════════

  进化引擎读取 5 份反思，发现模式：
    → sense 维度反复出现 "定位困难"
    → capability_gap: "代码库导航"

  Propose: 创建新 skill "codebase-navigation"
           phase: sense
           内容: "先读 README 和目录结构，用 grep 定位关键符号..."

  Test: 在验证集上跑 → 通过率从 35% → 42%
  → 保留

═══ Episode 6-10: 带新 skill 运行 ══════════════════════════

  Skill library: [codebase-navigation]

  Episode 7: 修复失败。反思：
    sense: "定位到了正确文件（codebase-navigation 有效）"
    decide: "修改方案引入了新 bug"
    capability_gap: "需要修改前的影响分析策略"

═══ 进化轮 2 ══════════════════════════════════════════════

  Propose: 创建新 skill "change-impact-analysis"
           phase: decide
           内容: "修改代码前，先分析调用链和依赖关系..."

  Test: 验证集通过率 42% → 48%
  → 保留

═══ Episode 11-15: 继续进化 ════════════════════════════════

  Skill library: [codebase-navigation, change-impact-analysis]

  反思模式：codebase-navigation 的部分建议不适用于 monorepo
  → 进化引擎提出修改 codebase-navigation（突变）

  反思模式：Episode 12 加载了 change-impact-analysis 但无用
  → 标记观察，暂不操作（单次无用不触发凋亡）

═══ 长期稳态 ═══════════════════════════════════════════════

  Skill library 在 5-15 个 skills 之间动态伸缩
  - 有用的 skills 被保留和持续微调
  - 无用的 skills 被逐步淘汰
  - 新的 capability gap 触发新 skill 的诞生
```

---

## 6. Environment Universality

### 6.1 系统即 Agent，环境即选择压力

**不需要特殊的环境适配层。**

不同环境类型通过不同的**工具集**接入，agent 的行为通过 skill library 自动适应：

| 环境类型 | 工具集 | feedback 信号 |
|----------|-------|--------------|
| Gym-style | `observe()`, `step()`, `reset()` | reward（定量） |
| SWE-bench | `read_file()`, `write_file()`, `bash()`, `test()` | test pass/fail（定量） |
| 搜索型 | `search()`, `browse()`, `extract()` | answer accuracy（定量） |
| 开放对话 | `read()`, `write()` | 任务完成度（定性/自评） |

Agent 的 soul.md 和 cognitive skills 是跨环境通用的。Learned skills 在特定环境中进化产生。

### 6.2 为什么不需要适配

每个 benchmark 只是一种选择压力。系统不需要"知道"自己在什么 benchmark 上——它只需要：

1. 用可用工具与环境交互
2. 获取可获得的反馈信号
3. 按 Reflect → Propose → Test 循环进化 skill
4. Skill library 自然趋向该环境下的最优配置

**环境适应不是一个需要单独解决的问题——它就是 skill 进化本身。**

### 6.3 跨环境迁移

在环境 A 中进化出的 skill library 可以直接带入环境 B：

- **通用 skills**（如"仔细验证后再提交"）在新环境中仍然有用
- **特化 skills**（如"Treasury 表格解析"）在新环境中不会被加载（agent 判断不相关）
- 新环境的选择压力会驱动新 skills 的产生，同时保留跨环境有效的旧 skills

这已被 EvoSkill 论文实证验证：SealQA 上进化出的 search-persistence skill 零样本迁移到 BrowseComp，提升 5.3%。

---

## 7. Biological Mapping

### 7.1 完整对照表

```
生物学                   系统                        功能/说明
──────────────          ──────────────              ──────────────

基因组 (Genome)          skill library 全体          agent 全部可遗传信息
基因组调控区              soul.md                     控制所有基因的表达方式
管家基因                  cognitive/*.md              基础认知功能，所有环境都需要
组织特异性基因            skills/*/SKILL.md           特定环境下的功能基因
染色体结构                SWDV 四维分类               组织基因的框架
基因                     单个 SKILL.md               独立的功能单元
基因表达                  load_skill()               按需激活
转录因子                  phase tag                   决定基因在何种条件下表达
干细胞                    agent + soul + cognitive     未分化的基线状态
分化                     创建 learned skill           获得环境特异性能力
突变                     修改 skill 内容              受控的能力微调
凋亡                     删除无贡献 skill             清除无用基因
自然选择                  验证集筛选                   适者生存
表观遗传                  不同环境中的不同加载模式      同一基因组，不同表达
有机体                    agent + 完整 skill library   适应特定环境的完整系统
```

### 7.2 关键生物学洞察的工程意义

**"基因不是一直表达的"** → Skill 按需加载，不是全部塞进 system prompt。这让系统能持有大量 skill 而不膨胀上下文。

**"突变是受控的，不是随机的"** → Skill 修改基于结构化失败归因（SWDV），不是随机改写 prompt。这让进化有方向性。

**"自然选择作用于表型，不是基因型"** → 选择压力来自外部 benchmark 表现，不是 skill 文件内容本身的"好看程度"。这防止自评幻觉。

**"发育先于分化"** → Agent 先以干细胞状态（只有 soul + cognitive）探索环境，积累经验后才触发分化（创建 learned skills）。不过早分化。

---

## 8. v0 Specification

### 8.1 文件结构（与仓库 `agent-evolve/` 对齐）

```
agent-evolve/
├── main.py                              # 入口：REPL / 单任务 / 自动进化
├── agent/
│   ├── soul.md                          # Layer 0: 始终加载
│   ├── loop.py / skills.py / tools.py   # 运行时
│   └── ...
├── skills/
│   ├── cognitive/                       # Layer 1: 按需加载
│   │   ├── sense/SKILL.md
│   │   ├── world-model/SKILL.md
│   │   ├── decide/SKILL.md
│   │   └── value/SKILL.md
│   └── learned/                         # Layer 2: 进化产生（初始可为空）
│       └── ...
└── evolve/
    ├── engine.py                        # 进化引擎
    └── logs/
        ├── reflections/                 # episode 反思记录 (*.yaml)
        └── evolution_log.md             # 进化日志
```

仓库根目录另有 `README.md`、`docs/`（如本架构文档）。

### 8.2 v0 实现范围

**做**：
- 单 agent + soul.md + 4 个 cognitive skills 的运行时
- `load_skill` tool 的两层注入机制
- 一个 gym-style 环境接口
- 基本的 Reflect → Propose → Test 进化循环
- 一个简单环境（如规则发现）上的端到端验证

**不做**：
- Cognitive skill 的进化（v0 中固定，只进化 learned skills）
- Soul.md 的进化（v0 中固定）
- Pareto frontier（v0 用简单的"比 baseline 好就保留"）
- 跨环境迁移实验
- 复杂 benchmark（先在简单环境上验证闭环）

### 8.3 成功标准

v0 的目标是验证一个命题：**通过 Reflect → Propose → Test 循环，系统能自动产生 learned skills，且这些 skills 能提升后续 episode 的表现。**

具体指标：
- 在目标环境上，进化后的 agent（带 learned skills）比基线 agent（只有 soul + cognitive）的 success rate 显著更高
- 进化产生的 skills 数量在合理范围（3-15 个）
- 进化产生的 skills 是可读、可解释的
