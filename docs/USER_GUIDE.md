# 使用指南

## MCP
将模型文件复制到输出。自定义配置放在`mcp`字段下。

当前实现mcp的任务类为`ModelCopy`。可配置字段包括
- save_onnx: bool, 是否保存onnx格式模型。默认值False
- remove_dummpy_opset: bool, onnx模型是否要移除多余opset。建议开启，NPU转换任务不支持多个opset同时存在的情形。默认值True

示例配置
```yaml
{
    "mcp": {
        "type": "ModelCopy",
        "save_onnx": true,
        "remove_dummpy_opset": true
    }
}
```

## 网络结构可视化
给定yaml配置，生成网络结构图。本功能仅支持通过组件装配方式构建的模型。功能依赖graphviz包，建议使用python 3.9版本。
```
# 安装graphviz
pip install graphviz
```

工具脚本为tools/visualize_model_from_config.py，用法如下
```
python tools/visualize_model_from_config.py [-h] [--format FORMAT]
                                      [--ignore_features]
                                      yml_path save_path

positional arguments:
  yml_path           path to a yaml config
  save_path          path where output figure will be saved

optional arguments:
  -h, --help         show this help message and exit
  --format FORMAT    save format of output figure. e.g. png, svg
  --ignore_features  not display feature nodes
```

Example:
```Bash
python tools/visualize_model_from_config.py '.\archives\custom_model_dag.yml' custom_model_dag.svg
```