# 开发规范
[TOC]
## 基本编码规范

遵循[华为Python语言编程规范](https://w3.huawei.com/tsl/#/standard/standardDetail?standardId=207531).

### 命名

类：CapWords
函数：lower_with_under
常量：CAPS_WITH_UNDER
模块和包命名：lower_with_under。包名应该用名词复数形式

### docstring注释风格

函数注释统一规范reStructuredText样式，对入参添加类型注解，以提高可读性

```python
  def __init__(self,
              cfg: EasyDict = None,
              model: AbstractModel = None,
              train_dataset: tf.data.Dataset = None,
              valid_dataset: tf.data.Dataset = None):
    """
    构建一个训练任务对象
    :param cfg: EasyDict, 示例
        {
            "epochs": 2
        }
    :param model: AbstractModel，需要执行训练的模型。默认值None
    :param train_dataset: tf.data.Dataset，训练集，默认值：None
    :param valid_dataset: tf.data.Dataset. 验证集，默认值：None
    :return None    
    """
```

### 主动写测试用例


## 功能扩展

### 定义新的Layer

Layer应当继承tensorflow.keras.layers.Layer类
内部模块建议优先使用Keras或networks.layers中现有的实现，并在__init__方法而非build方法中定义（推荐）
如果一定需要使用输入的shape或需要使用add_weight等方法，才考虑在build方法中定义
call方法的输入参数建议设置为(self, inputs, training=None, **kwargs)
get_config方法的输出应当为包含super().get_config()内容与当前Layer配置的字典

### 自定义训练循环

默认使用keras的model.fit API，如果需要修改训练step，可以写Callback（推荐）
Callback不能实现的再考虑重写train_step

```python
def train_step(self, data: Iterable) -> dict:
        """
        定义在fit中每个step的行为
        :param data:
        :return:
        """
        # Unpack the data. Its structure depends on your model and
        # on what you pass to `fit()`.
        x, y = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)  # Forward pass
            # Compute the loss value
            # (the loss function is configured in `compile()`)
            loss = self.loss_op(y, y_pred, regularization_losses=self.losses)

        # Compute gradients
        trainable_vars = self.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)
        # Update weights
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))
        # Update metrics (includes the metric that tracks the loss)
        self.compiled_metrics.update_state(y, y_pred)
        # Return a dict mapping metric names to current value
        return {m.name: m.result() for m in self.metrics}


  # 官方代码中的train_step实现
  def train_step(self, data):
    """The logic for one training step.

    This method can be overridden to support custom training logic.
    For concrete examples of how to override this method see
    [Customizing what happends in fit](https://www.tensorflow.org/guide/keras/customizing_what_happens_in_fit).
    This method is called by `Model.make_train_function`.

    This method should contain the mathematical logic for one step of training.
    This typically includes the forward pass, loss calculation, backpropagation,
    and metric updates.

    Configuration details for *how* this logic is run (e.g. `tf.function` and
    `tf.distribute.Strategy` settings), should be left to
    `Model.make_train_function`, which can also be overridden.

    Args:
      data: A nested structure of `Tensor`s.

    Returns:
      A `dict` containing values that will be passed to
      `tf.keras.callbacks.CallbackList.on_train_batch_end`. Typically, the
      values of the `Model`'s metrics are returned. Example:
      `{'loss': 0.2, 'accuracy': 0.7}`.

    """
    # These are the only transformations `Model.fit` applies to user-input
    # data when a `tf.data.Dataset` is provided.
    data = data_adapter.expand_1d(data)
    x, y, sample_weight = data_adapter.unpack_x_y_sample_weight(data)
    # Run forward pass.
    with backprop.GradientTape() as tape:
      y_pred = self(x, training=True)
      loss = self.compiled_loss(
          y, y_pred, sample_weight, regularization_losses=self.losses)
    # Run backwards pass.
    self.optimizer.minimize(loss, self.trainable_variables, tape=tape)
    self.compiled_metrics.update_state(y, y_pred, sample_weight)
    # Collect metrics to return
    return_metrics = {}
    for metric in self.metrics:
      result = metric.result()
      if isinstance(result, dict):
        return_metrics.update(result)
      else:
        return_metrics[metric.name] = result
    return return_metrics
```

### 自定义预测和测试单步

如果要修改Model.predict、Model.evaluate方法的行为，可以重写predict_step和test_step。不要直接重写predict或evaluate，因为keras的实现是优化过的

```python
    def predict_step(self, data):
        data = data_adapter.expand_1d(data)
        x, _, _ = data_adapter.unpack_x_y_sample_weight(data)
        return self(x, training=False)
    
    def test_step(self, data):
        data = data_adapter.expand_1d(data)
        x, y, sample_weight = data_adapter.unpack_x_y_sample_weight(data)
    
        y_pred = self(x, training=False)
    
        y = y['label'] if isinstance(y, dict) else y
        y_pred = y_pred['pred'] if isinstance(y_pred, dict) else y_pred
        # Updates stateful loss metrics.
        self.compiled_loss(
            y, y_pred, sample_weight, regularization_losses=self.losses)
        self.compiled_metrics.update_state(y, y_pred, sample_weight)
        # Collect metrics to return
        return_metrics = {}
        for metric in self.metrics:
            result = metric.result()
            if isinstance(result, dict):
                return_metrics.update(result)
            else:
                return_metrics[metric.name] = result
        return return_metrics

```

## MLOPS路径说明

1. 任务配置的数据集会挂载在/opt/huawei/dataset/dataDir/路径下
   数据集目录结构
   '''
   $scene_name/$model_id/
   -- model/($version，默认为not_use)/$date # 保存模型文件
   ----modelfile
   ----score.csv
   -- config # transform输出文件
   ----$date
   -- log
   -- data # TFRecord文件
   ----$date
   ------train
   ------valid
   ------test
   '''
   2.特征集、组合配置、yaml配置挂载在/opt/huawei/schedule-train/algorithm
   目录结构
   '''
   -algorithm
   -- train.config
   -- $全部代码文件，run.py等
   '''




## 调试
### 本地调试

### MLOPS调试
通过zip.py打包代码
```
python zip.py zip_outputs/output.zip
```

探索环境算法包上传 https://wiki.huawei.com/domains/1465/wiki/6348/WIKI202408264405504

## 代码提交
commit信息模板
[TicketNo:][DTS|AR]xxxx  
[Description:]xxx
[Binary Source:]NA
