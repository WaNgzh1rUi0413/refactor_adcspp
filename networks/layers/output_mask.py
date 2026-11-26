import logging

import tensorflow as tf
from tensorflow.keras.layers import Layer

from utils.io import get_specified_feature_map_dict


class MaskCalculator(Layer):
    """
    判断整数字段是否在mask_dict中, 生成对应mask
    """

    def __init__(self, mask_dict, map_method='none', name=None, **kargs):
        super(MaskCalculator, self).__init__(name=name)

        task_nums = [len(v) for v in mask_dict.values() if isinstance(v, list)]
        if len(set(task_nums)) > 1:
            raise ValueError("The number of tasks for each feature must be the same.")
        self.task_num = task_nums[0]

        self.mask_dict = mask_dict
        self.map_method = map_method

        # 初始化group_constants字典，存储mask_config特征映射后的值
        self.group_constants = {}
        for feature in mask_dict:
            if self.map_method == 'none':
                group_ids = []
                for feature_vals in mask_dict[feature]:
                    group_ids.append(tf.constant(feature_vals, dtype=tf.int64))
                self.group_constants[feature] = group_ids
            elif self.map_method == 'featuremap':
                featuremap = get_specified_feature_map_dict(feature)
                group_ids = []
                for feature_vals in mask_dict[feature]:
                    feature_ids = [featuremap.get(feature_val) for feature_val in feature_vals]
                    group_ids.append(tf.constant(feature_ids, dtype=tf.int64))
                self.group_constants[feature] = group_ids
            else:
                raise NotImplementedError("Hash_id is not implemented yet.")
        logging.info("Initiated MaskCalculator %s with mask_dict: %s, map_method: %s", name, self.mask_dict,
                     self.map_method)

    def call(self, inputs, training=None, **kwargs):
        loss_mask = []
        for index in range(self.task_num):
            task_mask = []
            for task_feature_name in self.mask_dict:
                # 输入的mask字段 Tensor
                task_raw_features = inputs.get(task_feature_name)
                group_constant = self.group_constants.get(task_feature_name)[index]
                group_mask = tf.cast(tf.equal(task_raw_features, group_constant), dtype=tf.float32)
                group_mask = tf.expand_dims(tf.reduce_sum(group_mask, axis=-1), axis=-1)
                # task_mask元素为[(None, 1), ...], 长度为mask配置字段个数
                task_mask.append(group_mask)
            # 如果用多个字段取mask, 那么取并集
            if len(task_mask) > 1:
                task_mask = tf.concat(task_mask, axis=1)
                task_mask = tf.reduce_max(task_mask, axis=1, keepdims=True)
            else:
                task_mask = task_mask[0]
            # loss_mask元素为[(None, 1)], 长度为self.task_num
            loss_mask.append(task_mask)
        # 返回 list, 每个元素代表对应task的mask, 维度为(None, 1)
        return loss_mask

    def get_config(self):
        config = super(MaskCalculator, self).get_config()
        config.update({
            "mask_dict": self.mask_dict,
            "map_method": self.map_method
        })
        return config
