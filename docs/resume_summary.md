# Resume Summary

## 1. 简历 4 Bullet 强数据版

- 独立搭建 KDD Cup 2026 Data Agents 复杂数据分析 LLM Agent，支持 `task.json` 任务加载、CSV/SQLite/JSON/文档多源上下文读取、ReAct 工具调用和结构化 `prediction.csv` 输出。
- 针对官方 column signature matching 评分规则设计输出校验与后处理，处理冗余列惩罚、数值/空值归一、ID 类型保持、missing prediction 防护等工程问题。
- 完成 Linux/amd64 Docker 官方提交链路，适配无外网、统一模型 API、`/input` 只读、`/output` 写入、任务级 timeout 与 12h 总运行预算约束。
- 本地 public/demo benchmark 50 tasks；保留 manifest 显示 Docker smoke avg score 0.6698、47/50 valid predictions、0 malformed CSV；历史本地记录约 0.7047 avg score、约 34/50 perfect tasks，完整 traces 未纳入公开 repo。

## 2. 面试 STAR 讲述版

Situation: 我以非工程背景独立参加 KDD Cup 2026 Data Agents，需要在官方约束下构建一个能自动完成复杂数据分析任务的 LLM Agent，而不只是写单题脚本。

Task: 系统需要读取自然语言问题和多源 context，自动选择 CSV、SQLite、JSON、文档和 Python/SQL 工具，生成符合官方评测格式的 `prediction.csv`，并能通过 Docker 在无外网环境里运行。

Action: 我实现了 ReAct Agent、工具注册、只读 SQL、子进程 Python 执行、JSON action fallback parser、任务级 timeout、missing prediction 防护、输出 CSV 校验，以及面向 column signature scoring 的冗余列控制和 ID 类型修正。

Result: 项目完成了官方有效评测提交链路，并沉淀了可复盘的 Agent 工程经验。公开版刻意不包装成获奖项目，而是展示系统设计、评测理解、工程约束处理和 failure analysis 能力。

## 3. 一分钟口头介绍版

这是我独立完成的一个 KDD Cup 2026 Data Agents 项目整理版。它的核心不是宣称比赛名次，而是展示我如何把一个复杂数据分析 LLM Agent 从任务读取、工具调用、输出校验到 Docker 官方提交完整跑通。

系统会读取 `task.json` 和多源 context，包括 CSV、SQLite、JSON 和文档，然后通过 ReAct loop 调用 SQL、Python 和文件读取工具，最后生成 `prediction.csv`。我重点处理了几个真实工程难点：tool calling JSON 不稳定、官方评分忽略列名但惩罚冗余列、ID 和数值格式容易错、hidden set 和 public set 分布不一致，以及 Docker 无外网和总 runtime 预算约束。

这个项目最适合用来说明我能理解 AI Agent 的产品目标、评测机制和工程边界，也能把失败原因复盘成下一轮系统改进方案。
