import tensorflow as tf
import json
from tensorflow.keras.layers import Layer


class DynamicLambda(Layer):
    """
    动态Lambda层，支持通过单个字符串参数传递表达式和依赖项
    
    参数:
        expr: 字符串类型，格式为 "表达式|依赖项字典JSON字符串"
                  例如: "scale(relu(x))|{\"relu\": \"lambda x: tf.maximum(0, x)\", \"scale\": \"lambda x: x * 2\"}"
              也可以为纯表达式
                  例如："tf.reverse(x, axis=[1,])"
    """
    def __init__(self, expr, **kwargs):
        super(DynamicLambda, self).__init__(**kwargs)
        self.expr, self.dependencies_str = self._parse_expr_string(expr)
        self.dependencies = self._parse_dependencies()
        self.lambda_func = self._create_function()

    def _parse_expr_string(self, expr_str):
        """解析表达式和依赖项字符串"""
        parts = expr_str.split('|', 1)
        if len(parts) == 1:
            return parts[0], "{}"
        return parts[0], parts[1]

    def _parse_dependencies(self):
        """解析依赖项JSON字符串并转换为函数"""
        try:
            dependencies_dict = json.loads(self.dependencies_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in dependencies: {self.dependencies_str}") from e

        parsed_dependencies = {}
        for name, code in dependencies_dict.items():
            try:
                parsed_dependencies[name] = eval(code, {"__builtins__": None, "tf": tf})
            except Exception as e:
                raise ValueError(f"Error compiling dependency '{name}': {str(e)}") from e
        return parsed_dependencies

    def _create_function(self):
        """创建表达式执行函数"""
        allowed_namespace = {'tf': tf, **self.dependencies}
        try:
            def exec_function(x):
                return eval(self.expr, {"__builtins__": None}, {'x': x, **allowed_namespace})
        except Exception as e:
            raise ValueError(f"Not able to compile '{self.expr}': {str(e)}") from e
        return exec_function

    def call(self, inputs):
        return self.lambda_func(inputs)

    def get_config(self):
        config = super(DynamicLambda, self).get_config()
        config.update({'expr': f"{self.expr}|{self.dependencies_str}"})
        return config
