<!-- synthetic: true, topic: multi-agent-orchestration -->
# Planner、Retriever、Writer 与 Critic 的协作

多智能体 RAG 常把任务拆为职责清晰的节点。Planner 先理解问题，判断是否需要实时搜索、图检索或本地知识库，并写出简短的规划理由。Retriever 按计划召回相关文档，把文本、chunk_id、来源和分数整理成统一证据。Writer 根据问题和证据组织答案与引用。Critic 检查答案是否被证据支持，检查引用格式和来源，再决定结束或请求修订。

这种拆分让每个节点有清楚的输入输出。Planner 输出检索策略，Retriever 输出 Document 列表，Writer 输出 answer 和 Citation 列表，Critic 输出 citations_valid 和 critic_feedback。状态对象应保存 retry_count、token_used、request_id 以及每个节点的 trace。后续节点不需要猜测上一步发生了什么，测试也能分别替换某个节点。

条件边比异常更适合表达流程路由。Critic 通过时进入结束节点，失败且 retry_count 尚未达到上限时回到 Writer。每次回写前增加重试计数，并把反馈传给 Writer。达到上限后进入兜底节点。节点内部抛异常适合表示不可恢复的程序错误，不能把普通的引用失败当作图的路由机制。

多 Agent 并不自动带来更高质量。职责过多会增加调用次数，状态传递也可能丢失信息。设计时应保持每个节点的提示和数据模型稳定，记录输入输出摘要，使用离线 mock 覆盖成功、非法引用、重复修订和超限兜底路径。这样才能判断改进来自编排本身，还是来自更多的模型调用。

节点之间传递结构化模型比传递任意字典更容易维护。Document、Citation 和 NodeTrace 的字段应在边界处验证，缺少来源或标识时立即进入错误状态。这样既降低节点耦合，也让单元测试能够精确断言每个阶段的行为。

实施这类系统时，设计者还应记录数据版本、模型版本和配置版本。发生质量变化时，先比较这些可追溯信息，再判断是语料、索引、提示还是流程发生了变化。离线测试与线上日志结合，才能持续维护可靠性。
