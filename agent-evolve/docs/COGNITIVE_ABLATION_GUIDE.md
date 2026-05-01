# 认知消融实验指南

本指南面向 `agent-evolve` 框架的两类消融实验：

1. **Ablation 1（去 SWDV）**：完全去掉 SWDV 认知层 + 层级 skill 结构。
2. **Ablation 2（SWDV 内部消融）**：保留 SWDV 框架，但只启用部分认知器官。

整个改造遵循一个核心原则：**默认行为保持原样**，所有消融行为都通过新增的
`CognitiveConfig` 接口控制；现有训练 / 评测脚本无需改动即可复用。

---

## 1. 消融实验设计

### 1.1 框架的三层耦合面

为了让消融可控、可解释，所有改动只发生在以下四个底层接口：

| 编号 | 接口 | 文件 | 控制点 |
| --- | --- | --- | --- |
| A | Agent 系统提示 | `agent/loop.py::AgentLoop._build_system_prompt` | soul / cognitive 段落 / skill 描述 |
| B | 反思 schema | `agent/value_prompts.py` + `agent/value.py` | YAML 模板 + normalizer |
| C | 进化 proposal | `evolve/engine.py::EvolveEngine.propose / apply` | system / user prompt + skill frontmatter |
| D | Skill 可见性 | `agent/skills.py::SkillLoader._visible_items` | 按 layer / phase 过滤 |

外层循环（`auto_run`、`auto_run_parallel`、`eval_run`、`eval_run_parallel`）只是把
`CognitiveConfig` 透传到上述四个接口，**不分叉训练 / 评测主干逻辑**。

### 1.2 Ablation 1：完全去掉 SWDV + 层级 skill

**实验语义**：构造一个没有 SWDV 认知先验、没有 cognitive skill、没有 SWDV 归因
的 baseline，仅保留 `learned/` 下可进化的 skill。

**具体细节**：

- **Agent 提示（接口 A）**
  - 不读取 `agent/soul.md`，使用一段精简的“通用任务 agent”身份说明。
  - 提示中不再出现 Sense / World-Model / Decide / Value 任何字眼。
  - skill 描述列表标题改为 `Available learned skills:`，强调只剩 learned 一层。
- **反思（接口 B）**
  - 不再生成 `swdv_attribution` / `capability_gap` / `counterfactual`。
  - 改为 generic schema：
    - `outcome` + `skill_effects` 保留（保持外部信号 → 评估能力的链路）。
    - 新增 `failure_analysis`（失败描述 + 证据 + 推理）。
    - 新增 `improvement_hypothesis`（建议的行为变化 + 预期效果 + 置信度）。
    - 保留 `uncertainty` / `reflection_quality`。
  - 反思仍然按 episode 写入磁盘，evolve engine 仍然读取它。**不**通过“关闭反思”来表达消融。
- **进化（接口 C）**
  - `propose()` 的 system prompt 明确告知“无 SWDV、不要写 phase tag、依据 failure_analysis + improvement_hypothesis 决策”。
  - `apply()` 写入 SKILL.md 时，自动剥离 `phase:` frontmatter，确保磁盘上的 learned skill 不带 phase。
- **Skill 可见性（接口 D）**
  - 加载阶段忽略 phase tag（任何 phase 的 learned skill 都可见）。
  - cognitive 层即使存在文件也被屏蔽。

**为什么不直接把反思关掉**：进化 engine 完全依赖反思 JSON 作为输入；如果反
思关闭，evolve 就只能读 final response 或 raw trace，会引入新的不可控变量。
Generic schema 让“去 SWDV”和“保留 learned skill 进化”两件事彼此独立，
更利于做对比实验。

### 1.3 Ablation 2：SWDV 内部器官消融

**实验语义**：保留 SWDV 整套框架，但只允许某些认知器官参与。可以做：

| 实验名 | enabled_organs |
| --- | --- |
| Full | sense, world_model, decide, value |
| No-Sense | world_model, decide, value |
| No-WM | sense, decide, value |
| No-Decide | sense, world_model, value |
| No-Value | sense, world_model, decide |
| Only-Sense | sense |
| Only-WM | world_model |
| Only-Decide | decide |
| Only-Value | value |
| Sense+Decide | sense, decide |

**具体细节**：

- **Agent 提示（接口 A）**
  - 不再原样读取 `soul.md`，改用模板化构造：身份 + 仅 enabled 的器官段落 + skill 使用规则。
  - 没启用的器官（如 World-Model）不会出现在 prompt 中。
- **反思（接口 B）**
  - `swdv_attribution` 只包含启用的器官 key。
  - `capability_gap.phase` / `counterfactual.target_phase` 的枚举被裁剪到 enabled 集合，并在 normalize 阶段强制 clamp。
  - 反思 prompt 显式告知“disabled organs 视作 agent 设计中不可用的机制，不要把失败归因到那里”。
- **进化（接口 C）**
  - `propose()` system prompt 的 `phase:` 枚举改为 `sense|decide` 之类的受限集合。
  - `apply()` 写 SKILL.md 时若模型给出 disabled phase，自动 coerce 为第一个 enabled organ（避免污染实验设定）。
- **Skill 可见性（接口 D）**
  - learned skill 按 phase 过滤：phase ∈ enabled_organs 才可见，否则在 system prompt 描述列表与 `load_skill` 工具结果里都消失。
  - 没有 phase 的 learned skill 始终可见，避免误伤遗留 skill。

**Value 器官的特殊性**：Value 在 SWDV 中既是“反思的认知姿态”，又是框架的
post-episode reflection 模块。本设计把这两层概念解耦：

- `enabled_organs` 中是否包含 `value` 只影响 **运行时认知提示** 与
  **swdv_attribution 是否产生 value 这个 key**。
- 反思 pipeline 本身仍然执行（产出 outcome / skill_effects 等），保证进化链路连续。
- 如果想完全跳过反思，请使用 Ablation 1（`--cognitive-mode no_swdv`），
  这是被显式建模的实验维度，不要混在器官消融里。

---

## 2. 框架底层逻辑变更摘要

为支持上述消融，新增 / 改动如下文件。所有改动遵循“默认即原行为”的约束。

### 2.1 新增

- `agent/cognitive_config.py`
  - 新增 `CognitiveConfig`（frozen dataclass）。
  - 工厂方法：`CognitiveConfig.default()`、`CognitiveConfig.no_swdv()`、`CognitiveConfig.swdv_partial(organs)`。
  - `to_dict()` / `from_dict()` 用于实验记录与 worker 序列化。
  - 暴露 `SWDV_ORGANS`、`MODE_FULL_SWDV`、`MODE_PARTIAL_SWDV`、`MODE_NO_SWDV` 常量。

- `tests/test_cognitive_ablation.py`
  - 27 个测试覆盖：config 工厂 / loader 过滤 / prompt 构造 / value normalize / evolve 提案 / agent prompt 装配 / 端到端反思（mock LLM）。

### 2.2 改动

- `agent/skills.py`
  - `SkillLoader` 增加 `cognitive_config` 参数。
  - 新增 `_visible_items()` 与 `visible_skills()`：基于 `enabled_organs` 与 `use_cognitive_skills` 做 hard filtering。`get_descriptions / get_full_context / get_content` 都走可见集合。
  - 默认调用路径输出与改造前完全一致。

- `agent/value_prompts.py`
  - 保留原 `REFLECTION_PROMPT / VALUE_STEP_ORDER / VALUE_STEP_PROMPTS` 常量（默认行为不变）。
  - 新增 `ReflectionPromptSpec` 与 `build_reflection_prompt_spec(config)`，按模式返回 intro prompt / step 顺序 / 每步 prompt / schema 标签。

- `agent/value.py`
  - `normalize_reflection` 新增可选 `enabled_organs`。
  - `enabled_organs=None`（默认）时严格保持旧行为；显式传入时按 enabled organs 过滤 swdv_attribution，并 clamp `capability_gap.phase` / `counterfactual.target_phase`。
  - 新增 `normalize_generic_reflection`，输出 `failure_analysis` / `improvement_hypothesis` 替代 SWDV 字段，仍保留 `skill_effects` / `outcome` 等公共字段及 `skills_helpful/unhelpful/misused` 别名。

- `agent/loop.py`
  - `AgentLoop` 增加 `cognitive_config` 参数；自动同步给内部 `SkillLoader`。
  - `_build_system_prompt` 按模式选择：
    - `swdv` → 原样读取 `agent/soul.md`（与改造前一致，可保留用户对 soul 的手工修改）。
    - `swdv_partial` → 用 `_build_partial_swdv_soul` 模板化 soul，只包含启用的器官段落。
    - `no_swdv` → 使用 `_NO_SWDV_BASE_PROMPT`，去掉 SWDV 字眼。
  - `reflect()` 通过 `build_reflection_prompt_spec` 选择 prompt 与 step 顺序，并按 schema 调用 `normalize_reflection` 或 `normalize_generic_reflection`。
  - 非默认配置时在反思 JSON 顶层附加 `reflection_schema` 与 `cognitive_config` 字段，便于离线分析。默认配置不附加，保留 byte-equivalent 输出。

- `evolve/engine.py`
  - `EvolveEngine` 增加 `cognitive_config` 参数。
  - `propose()` 按模式切换 system / user prompt：
    - `swdv` → 原 prompt 一字不变。
    - `swdv_partial` → `phase` 枚举改为受限集合，提示词显式禁止 disabled phase。
    - `no_swdv` → 取消 phase 字段要求，告诉模型反思已是 generic schema。
  - `apply()` 调用 `_strip_phase_from_frontmatter`（no_swdv）或 `_coerce_phase_in_frontmatter`（swdv_partial）确保磁盘上 SKILL.md 与实验设定一致。
  - `test()` 中构造的 validation `AgentLoop` 现在也透传 `cognitive_config`（之前会退化成默认 SWDV）。
  - `_build_proposal_context` 在非默认配置下顺带写入 `cognitive_config` 字段，便于复现。

- `main.py`
  - 新增 CLI：`--cognitive-mode` ∈ {swdv, swdv_partial, no_swdv}；`--enabled-organs` 接受逗号分隔的器官名。
  - 新增 `_build_cognitive_config(mode, organs_csv)`：解析 + 校验 + 构造 `CognitiveConfig`。
  - 把 `cognitive_config` 一路下传到：`repl` / `single_episode` / `eval_run` / `auto_run` / `auto_run_parallel` / `eval_run_parallel` / `_run_episode_isolated` / `_run_episode_eval_only`。
  - `ExperimentRecorder.config` 中写入 `cognitive_config.to_dict()`，监控日志里能直接看到本次实验的消融条件。

### 2.3 默认行为保持机制

测试 `test_cognitive_ablation.py` 显式锁定以下不变量：

- `CognitiveConfig.default() == CognitiveConfig()`，并且 `is_default` 为 True。
- `build_reflection_prompt_spec(default)` 的 intro / step 顺序 / step prompts 与 legacy `REFLECTION_PROMPT` / `VALUE_STEP_ORDER` / `VALUE_STEP_PROMPTS` 完全相等。
- `_full_swdv_propose_system()` 包含旧 prompt 中的关键文本。
- `normalize_reflection(raw)`（不传 enabled_organs）的输出 key 集合与改造前一致，且 swdv_attribution 完整四器官。
- 默认模式的反思 JSON 不写入 `reflection_schema` / `cognitive_config`，避免把新字段污染历史经验回放。

---

## 3. 使用方式

所有消融通过 CLI flag 触发；不需要改训练 / 评测脚本。

### 3.1 CLI 参数

```text
--cognitive-mode {swdv,swdv_partial,no_swdv}
    认知消融模式，默认 swdv（即原框架行为）。

--enabled-organs <csv>
    当 --cognitive-mode=swdv_partial 时生效，指定要保留的认知器官。
    取值范围：sense, world_model, decide, value
    其它模式下该参数被忽略（默认值不会触发任何过滤）。
```

> 任何模式下原有的 `--task` / `--evolve` / `--eval` / `--episodes` /
> `--evolve-every` / `--experiment` / `--parallel-episodes` / `--resume` /
> `--skills-dir` / `--snapshot-skills-dir` 等均保持不变。

### 3.2 默认（baseline，原框架）

```bash
python main.py --evolve --task omni_math \
    --episodes 80 --evolve-every 10 \
    --experiment omni_math_full_swdv
```

行为：与改造前一致；反思包含完整 SWDV 字段；evolve 提案要求 phase tag。

### 3.3 Ablation 1：完全去 SWDV

```bash
python main.py --evolve --task omni_math \
    --episodes 80 --evolve-every 10 \
    --experiment omni_math_no_swdv \
    --cognitive-mode no_swdv
```

行为：

- agent system prompt 中不再出现 Sense/World-Model/Decide/Value。
- 每个 episode 反思 JSON 是 generic schema：`failure_analysis` + `improvement_hypothesis`。
- evolve engine 写入的 `skills/learned/<name>/SKILL.md` frontmatter 不含 `phase:`。
- `monitor/raw_logs/<experiment>/meta.json` 的 `config.cognitive_config.mode == "no_swdv"`。

评测同一组 learned skill：

```bash
python main.py --eval --task omni_math \
    --episodes 200 \
    --skills-dir skills_no_swdv \
    --experiment omni_math_no_swdv_eval \
    --cognitive-mode no_swdv
```

### 3.4 Ablation 2：SWDV 内部器官消融

去掉 World-Model 器官：

```bash
python main.py --evolve --task clwebbench:shopping \
    --episodes 60 --evolve-every 6 \
    --experiment clwebbench_no_world_model \
    --cognitive-mode swdv_partial \
    --enabled-organs sense,decide,value
```

只保留 Sense + Decide：

```bash
python main.py --evolve --task omni_math \
    --episodes 80 --evolve-every 10 \
    --experiment omni_math_only_sense_decide \
    --cognitive-mode swdv_partial \
    --enabled-organs sense,decide
```

行为：

- system prompt 中 SWDV 段落只包含 `sense` 和 `decide`。
- 反思 `swdv_attribution` 只产 `sense` 和 `decide` 两个 key；`capability_gap.phase` 和 `counterfactual.target_phase` 被 clamp 到这两个值。
- evolve 提案 prompt 的 `phase` 枚举为 `sense|decide`；模型若试图写其它 phase，`apply()` 会自动 coerce 为 `sense`。
- learned skill 中 `phase: world_model` 或 `phase: value` 的会从 system prompt 描述里隐藏，且 `load_skill` 也无法加载它们。

### 3.5 与 `--parallel-episodes` 联用

并行训练 / 评测路径已经透传 `cognitive_config`：

```bash
python main.py --evolve --task swebench:lite:test \
    --episodes 80 --evolve-every 8 \
    --parallel-episodes 8 \
    --experiment swebench_no_swdv \
    --cognitive-mode no_swdv
```

每个 worker 子进程通过 pickling 拿到同一份 `CognitiveConfig`，行为一致。

### 3.6 实验记录字段

`monitor/raw_logs/<experiment>/meta.json` 里的 `config` 现在固定包含
`cognitive_config`，例如：

```json
{
  "config": {
    "task": "omni_math",
    "episodes": 80,
    "evolve_every": 10,
    "model": "gpt-4o",
    "max_turns": 50,
    "cognitive_config": {
      "mode": "swdv_partial",
      "enabled_organs": ["sense", "decide"],
      "use_soul": true,
      "use_cognitive_skills": true,
      "use_swdv_reflection": true,
      "use_skill_phase_tags": true
    }
  }
}
```

每个 episode 反思 JSON 在非默认模式下也会带 `reflection_schema` 与
`cognitive_config` 字段，便于在分析 notebook 中按消融条件 group-by。

### 3.7 推荐对比矩阵

针对 Omni-MATH / CLWebBench 等已经接入的 benchmark，建议至少覆盖如下组合，
以同时回答“SWDV 整体是否有用”与“哪个器官最关键”：

| 实验名 | --cognitive-mode | --enabled-organs |
| --- | --- | --- |
| full | swdv | (默认) |
| no_swdv | no_swdv | (忽略) |
| no_sense | swdv_partial | world_model,decide,value |
| no_world_model | swdv_partial | sense,decide,value |
| no_decide | swdv_partial | sense,world_model,value |
| no_value | swdv_partial | sense,world_model,decide |
| only_sense_decide | swdv_partial | sense,decide |

每组使用相同的 `--episodes` / `--evolve-every` / 数据集 split / model，
独立 `--experiment` 名称，使得 monitor 日志互不干扰。

---

## 4. 复现性与回归保障

- **单元 + 端到端测试**：`python tests/test_cognitive_ablation.py` 共 27 项，
  覆盖：config 工厂、loader 过滤、prompt 构造、value normalize、evolve
  propose / apply、agent system prompt 装配、mock LLM 端到端反思。
  所有用例均通过；不依赖真实 LLM 与外部任务环境。
- **默认不变性**：测试明确锁定 `CognitiveConfig.default()` 路径下的 prompt /
  schema / engine 文本与改造前一致；任何后续修改若破坏默认行为，对应测试会
  立刻失败。
- **CLI 校验**：`_build_cognitive_config` 在 `swdv_partial` 模式下若 organs
  为空或包含未知值，会 `SystemExit` 并给出明确错误信息，避免静默退化。

---

## 5. 注意事项

1. **Omni-MATH / CLWebBench 当前没有 validation hook**，进化默认进入
   `probation` 状态，`apply()` 不会被回滚。这与消融实验本身无关，但解读
   skill 演化轨迹时需要意识到这一点（skill 一旦 apply 即生效）。
2. **partial SWDV 中 learned skill 的 phase 过滤是 hard filter**：被禁用
   phase 的 learned skill 不仅在 prompt 描述里消失，`load_skill` 工具也会
   返回 `Error: Unknown skill ...`。如果想用旧 skill 库做 partial SWDV
   评测，请确认 skill phase 设置与 `--enabled-organs` 兼容，必要时把
   skill phase 改成 enabled 集合内的值。
3. **`--cognitive-mode no_swdv` 写出的 SKILL.md 不带 phase**；用同一个
   skill 目录回到 `swdv` 模式做评测时，这些 skill 会被当作 “untagged
   learned skill” 全量加载，行为与默认模式相符，无需额外迁移。
4. **swdv_partial 不允许空 organ 集**。如果你希望器官全部禁用，请改用
   `--cognitive-mode no_swdv`，它有专门的 generic reflection schema。
5. **不要在同一个 `--experiment` 名下混跑不同 `--cognitive-mode`**，否则
   reflection 文件会被互相污染，evolve engine 的最近 K 个反思会同时包含
   不同 schema，产生未定义行为。每条消融用独立实验名即可。
