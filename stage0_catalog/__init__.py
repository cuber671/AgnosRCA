"""第 0 步「目录自动合成」（delta_rca/stage0_catalog）：让模型读系统自己的声明，写出第二层的证据目录。

流程：采集系统声明（harvest，零 LLM，只读 Prometheus）→ 逐「来源族」合成（prompt）→ 输出合约核对（contract，fail-fast）
→ 每条表达式对实时系统执行验证（verify）→ 拼成适配器 YAML（assemble，接入事实原样保留）。
这一步不读手写目录、不读任何案、不读真因；提示词与契约在本目录单源，指纹由单测锁定。
"""
