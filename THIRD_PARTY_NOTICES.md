# 代码、模型与数据来源

## 代码

本仓库的 [vendor/agent-lightning](vendor/agent-lightning/) 来自 Microsoft 的 [Agent Lightning v0.2.2](https://github.com/microsoft/agent-lightning/tree/289c9ca25b9cc8de23aba597e4e6a02a3c69d3a1)，保留核心包、构建信息、Spider 示例所需模块、原始版权头和 [MIT 许可证全文](vendor/agent-lightning/LICENSE)。未收录其他示例、上游测试、文档站点与工作流。

[补丁目录](patches/) 展示已应用的改动，包含奖励与轨迹记录、每次生成上限、过滤零 token 转换、Ray 临时目录与 vLLM 显式 KV 缓存转发。使用当前副本无需重复打补丁。Spider 执行评测器随上游示例提供，来源说明保留在 [exec_eval.py](vendor/agent-lightning/examples/spider/spider_eval/exec_eval.py) 与 [parse.py](vendor/agent-lightning/examples/spider/spider_eval/parse.py) 文件头。

PyTorch、VERL、vLLM、LangGraph 等依赖经安装取得，受各自许可证约束。随附的上游许可证仅对应其覆盖的文件。

## 数据

实验使用 [Spider 1.0](https://yale-lily.github.io/spider)，原论文为 Yu 等人发表于 EMNLP 2018 的 *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*。

[数据准备脚本](scripts/prepare_spider.py) 使用 [HAL-9001/spider-databases](https://huggingface.co/datasets/HAL-9001/spider-databases) 提供的压缩包，按数据来源所列的 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 条款使用。压缩包 SHA-256 为 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`。

训练读取 `train_spider.json`。验证取 `dev.json` 的 `db_id`、`question`、`query` 三列，按 `sample(n=500, random_state=0)` 抽样。仓库只发布分组统计，无数据库、题目、参考答案或逐题模型输出。

## 模型

基础模型为 [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)，修订号 `2e1fd397ee46e1388853d2af2c993145b0f1098a`。[模型准备脚本](scripts/prepare_model_coder.py) 校验权重 SHA-256。模型许可和使用说明见上游模型卡，仓库不包含基础模型或训练后的检查点。
