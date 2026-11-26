import inspect
import copy
import logging
from typing import Any, Dict

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Layer

from core.registry import ClassRegistry
from networks.ranking_networks.dnn import DNN
from utils.dag import parse_dependency


class ModuleRegistry(ClassRegistry[Layer]):
    """Keras层注册器"""

    def __init__(self, external_layers=None):
        """
        :param external_layers:
              外部自定义层路径或模块配置的字典列表，视为模块注册的参数字典，将被解包作为 kwargs 传给 `auto_register_from_module`
              示例配置:
              [
                {
                  "dir_path": "/opt/huawei/schedule-train/algorithm/algorithmrefs/WiseRec/modelflow",
                  "project_root": "/opt/huawei/schedule-train/algorithm/algorithmrefs/WiseRec",
                  "name_prefix": "wiserec_",
                  "exclude_patterns": ["test"]
                }
              ]
        """
        super().__init__(base_class=Layer, registry_name="Layer")

        # 自动注册Keras原生层
        self._register_keras_native_layers()
        # 自动注册内部 networks 所有模块
        self.auto_register_from_module(module_path='networks', exclude_patterns=['network_builder'])
        self.auto_register_from_module(module_path='features.operators')
        # 自动注册外部路径中的所有模块
        self.external_layers = external_layers or []
        for external_layer_path in self.external_layers:
            self.auto_register_from_path(**external_layer_path)

    def _register_keras_native_layers(self) -> None:
        """注册Keras原生层"""
        import tensorflow.keras.layers as keras_layers

        for name, obj in inspect.getmembers(keras_layers):
            if (
                    inspect.isclass(obj)
                    and issubclass(obj, Layer)
                    and obj != Layer
            ):
                self.register(name, obj)
                logging.debug("Registered Keras native layer: %s", name)


class CustomNetwork(Model):
    def __init__(self, network_config: Dict[str, Any], **kwargs):
        super().__init__(**kwargs)
        self.config = network_config
        self.module_configs = copy.deepcopy(self.config.get('seq_interactions', []))
        self.module_configs += self.config.get('field_interactions', [])
        self.module_configs += self.config.get('modules', [])
        # 校验配置是否为合法的DAG
        self._validate_dependency_graph()
        # 从当前包(network)获取注册器
        self.registry = ModuleRegistry(external_layers=self.config.get('external_layers', []))
        # 初始化模块(layer/network)字典
        self.modules = {}
        # 构建模块
        self._build_modules()
        self.module_outputs = None

    def call(self, inputs: Dict[str, tf.Tensor], training=None):
        module_outputs = {**inputs}
        for module_config in self.module_configs:
            module_name = module_config.get('name')
            module = self.modules.get(module_name)

            inputs_config = module_config.get('inputs')
            args_config = module_config.get('args', [])
            kwargs_config = module_config.get('kwargs', {})

            resolved_args = self._resolve_module_input(args_config, module_outputs)
            resolved_kwargs = self._resolve_module_input(kwargs_config, module_outputs)

            if inputs_config is not None:
                resolved_inputs = self._resolve_module_input(inputs_config, module_outputs)
                module_output = module(resolved_inputs, *resolved_args, **resolved_kwargs, training=training)
            else:
                module_output = module(*resolved_args, **resolved_kwargs, training=training)

            self._put_module_output_into_module_outputs(module_name, module_output, module_outputs)

        # 根据source字段取出最终输出结果, 输入为{'name': 'source'}格式的字典, 输出为{'name': 'output_tensor'}格式的字典
        output_tensors = {}
        for output_name, output_source in self.config.get('outputs', {}).items():
            output_tensors[output_name] = self._resolve_module_input(output_source, module_outputs)

        self.module_outputs = module_outputs
        return output_tensors

    def get_config(self):
        super_config = super().get_config()
        super_config.update({'network_config': self.config})
        return super_config

    def _build_modules(self):
        """构建模块"""
        for module_config in self.module_configs:
            module_name = module_config.get('name')
            module_class_name = module_config.get('type')
            module_params = module_config.get('params', {})

            module_class = self.registry.get(module_class_name)
            module = module_class(name=module_name, **module_params)
            self.modules[module_name] = module
        module_name_dict = {module_name: type(module).__name__ for module_name, module in self.modules.items()}
        logging.info("Built network: %s", module_name_dict)

    @staticmethod
    def _put_module_output_into_module_outputs(module_name: str, module_output, module_outputs):
        """将模块输出放进module_outputs中"""
        # 如果Module输出为dict, 则将输出命名为module_name[key]
        if isinstance(module_output, dict):
            for key, out in module_output.items():
                module_outputs[f"{module_name}[{key}]"] = out
        # 如果Module输出为list或者tuple，则将多个输出命名为module_name[i]
        elif isinstance(module_output, (list, tuple)):
            for i, out in enumerate(module_output):
                module_outputs[f"{module_name}[{i}]"] = out
        # 否则，将输出直接命名为module_name
        else:
            module_outputs[module_name] = module_output

    def _validate_dependency_graph(self):
        """
        校验配置是否为合法的有向无环图
        当检测到以下非法情况时抛出：
            - 非法模块名
            - 非法输入格式
            - 依赖的模块存在但未初始化
            - 循环依赖
        """
        # 初始化模块与模块输入列表
        all_modules = []

        for module_config in self.module_configs:
            module_name = module_config.get('name')
            if not module_name:
                raise ValueError("Module name is required")
            if any(existing_module['name'] == module_name for existing_module in all_modules):
                raise ValueError(f"Duplicate module name: {module_name}")

            # 检查是否有提供至少一种参数输入方式
            m_inputs = module_config.get('inputs')
            m_args = module_config.get('args', [])
            m_kwargs = module_config.get('kwargs', {})

            # 汇总提取所有的依赖名
            dependencies = parse_dependency(m_inputs) + \
                           parse_dependency(m_args) + \
                           parse_dependency(m_kwargs)

            all_modules.append({
                'name': module_name,
                'dependencies': dependencies
            })

        # 解析依赖关系，校验依赖关系
        inited_modules = set()
        for module in all_modules:
            module_name = module['name']
            dependencies = module['dependencies']

            for dependency in dependencies:
                # 跳过外部输入（不在模块配置中的输入）
                if not any(m['name'] == dependency for m in all_modules):
                    continue

                if dependency not in inited_modules:
                    raise ValueError(f"Module {module_name} depends on '{dependency}' which is not inited")

                if dependency == module_name:
                    raise ValueError(f"Module {module_name} depends on itself")

            inited_modules.add(module_name)

    def _resolve_module_input(self, inputs_config, module_outputs: Dict[str, tf.Tensor]):
        """解析模块输入配置
        支持类型：
        - 基本类型（int, float等）：直接返回
        - 字符串：从module_outputs中查找对应的张量
        - 字典：递归处理每个值，返回相同结构的字典
        - 列表/元组：递归处理每个元素，返回列表

        :param inputs_config: 输入配置，可以是任意嵌套结构
        :param module_outputs: 包含所有可用张量的字典
        :return: 与输入同结构的解析结果
        """
        # 处理字符串类型（从module_outputs中查找张量）
        if isinstance(inputs_config, str):
            if inputs_config not in module_outputs:
                raise ValueError(f"Input '{inputs_config}' not found in current values")
            return module_outputs[inputs_config]

        # 处理字典类型（递归处理每个值）
        elif isinstance(inputs_config, dict):
            result = {}
            for key, value in inputs_config.items():
                result[key] = self._resolve_module_input(value, module_outputs)
            return result

        # 处理列表和元组类型（递归处理每个元素）
        elif isinstance(inputs_config, (list, tuple)):
            return [self._resolve_module_input(item, module_outputs)
                    for item in inputs_config]

        # 处理基本数据类型（直接返回）
        else:
            return inputs_config


class NetworkBuilder(object):
    @classmethod
    def build(cls, network_config: Dict[str, Any]) -> Layer:
        if network_config.get('type') == 'DNN':
            return DNN(network_config)
        if network_config.get("type") == "ESMMNetwork":
            from networks.esmm_network import ESMMNetwork
            return ESMMNetwork(network_config)
        return CustomNetwork(network_config, name=network_config.get('name', 'custom_network'))
