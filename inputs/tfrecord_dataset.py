import json
import logging
import os
from collections import OrderedDict
from typing import List, Dict
import copy

import tensorflow as tf

from utils.config.constants import DPP_MODEL_TRAIN_CONFIG, SEQ_MAX_LENGTH_KEY, MAX_INDEX_KEY, DPP_DATA_SUBDIR, \
    CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP, LOCAL_OUTPUT_DIR, MTP_DATA_DIR, WEIGHT_SEQ_KEY, WEIGHT_SEQ_ID_TYPE, \
    WEIGHT_SEQ_WEIGHT_TYPE
from utils.easydict import EasyDict
from utils.get_model_version import get_latest_dataset_period
from utils.global_variables import DEFAULT_INPUT_TYPE_MAPPING, MTP_TASK_CONFIG, IS_MTP
from .dataset import Dataset
from utils import global_variables as gv



class TFRecordDataset(Dataset):
    input_props = {}

    def __init__(self, input_conf: EasyDict = None):
        super(TFRecordDataset, self).__init__()
        self.input_column_conf = copy.deepcopy(input_conf.input_column)
        self.weight_seq = self.input_column_conf.pop(
            WEIGHT_SEQ_KEY) if WEIGHT_SEQ_KEY in self.input_column_conf else None
        self.date = MTP_TASK_CONFIG.date
        self.load_conf = input_conf.load_conf
        self.compression_type = self.load_conf.get("compression_type", None)
        self.cycle_length = self.load_conf.cycle_length
        self.block_length = self.load_conf.block_length
        self.num_parallel_calls = self.load_conf.num_parallel_calls
        self.shuffle_buffer_size = self.load_conf.shuffle_buffer_size
        self.shuffle_seed = self.load_conf.shuffle_seed
        self.batch_size = self.load_conf.batch_size
        self.prefetch_size = self.load_conf.prefetch_size
        self.buffer_size = self.load_conf.buffer_size
        self.parallel_load_method = self.load_conf.parallel_load_method
        self.cfg = input_conf

        if IS_MTP:
            self._init_mtp_conf()
        else:
            self._init_local_conf()

        self.feature_desc = self._get_feature_desc()
        # input_names_per_type形如{sparse_feature: [aid, age],...}
        self.input_names_per_type: Dict[str, List]
        self.input_props, self.input_names_per_type = self._parse_input_conf()
        TFRecordDataset.input_props = self.input_props

    def _init_mtp_conf(self):
        """
        初始化DPP相关参数
        :return:
        """
        period = self.date
        if gv.TOTAL_CONFIG.get("predict", {}).get("is_use_model_version", False):
            period = get_latest_dataset_period(gv.TOTAL_CONFIG, period)

        model_train_config_path = os.path.join(MTP_DATA_DIR, MTP_TASK_CONFIG.scene_name, MTP_TASK_CONFIG.model_id,
                                               "config", period, DPP_MODEL_TRAIN_CONFIG)
        # 存储maxIndex和seqMaxLength
        model_train_config_dict = json.loads(open(model_train_config_path, 'r').read())
        logging.info('modelTrain config content is %s', json.dumps(model_train_config_dict, indent=2))
        self.seq_max_length_dict = model_train_config_dict.get(SEQ_MAX_LENGTH_KEY)
        self.max_index_dict = model_train_config_dict.get(MAX_INDEX_KEY)
        self.data_path = {
            k: os.path.join(MTP_DATA_DIR, MTP_TASK_CONFIG.scene_name, MTP_TASK_CONFIG.model_id, "data", period, k)
            for k in DPP_DATA_SUBDIR
        }

    def _init_local_conf(self):
        """
        初始化本地训练相关参数
        :return:
        """
        model_train_config_path = os.path.join(LOCAL_OUTPUT_DIR, "config", DPP_MODEL_TRAIN_CONFIG)
        model_train_config_dict = json.loads(open(model_train_config_path, 'r').read())
        logging.info('modelTrain config content is %s', json.dumps(model_train_config_dict, indent=2))
        self.seq_max_length_dict = model_train_config_dict.get(SEQ_MAX_LENGTH_KEY)
        self.max_index_dict = model_train_config_dict.get(MAX_INDEX_KEY)
        self.data_path = {k: os.path.join(LOCAL_OUTPUT_DIR, "data", k) for k in DPP_DATA_SUBDIR}

    def _parse_input_conf(self):
        """
        获取输出特征相关的属性字典
        :return: input_props，输入字段的属性配置，这些信息将会在feature_process时用于特征嵌入；input_names_per_type，
        记录每一类特征中包含哪些具体的特征
        """
        input_props = {}
        input_names_per_type = {}
        if self.weight_seq:
            self._parse_weighted_input_conf(input_props, input_names_per_type)
        for input_column_type, input_column_conf_list in self.input_column_conf.items():
            input_names_per_type[input_column_type] = []

            for input_column_conf in input_column_conf_list:
                if isinstance(input_column_conf, str):
                    input_column_conf = {"name": input_column_conf}
                input_name = input_column_conf["name"]
                input_names_per_type[input_column_type].append(input_name)
                seq_max_length = self.seq_max_length_dict.get(input_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP))
                joint_name = input_column_conf.get("joint_name")
                # 如果max_index字段中存在key input_name，说明该特征在transform中没有被配置为joint编码，配置是错误的
                if joint_name and self.max_index_dict.get(input_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP)):
                    raise ValueError(
                        "The feature %s cannot use joint_encoding. You must set joint encoding in the transform task; "
                        "please check the configuration." % input_name)
                max_index = self.max_index_dict.get(
                    joint_name or input_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP))
                self._set_input_props(joint_name, input_column_type, input_name, seq_max_length, max_index, input_props)

        return input_props, input_names_per_type

    def _parse_weighted_input_conf(self, input_props: Dict, input_names_per_type: Dict):
        """
        解析加权序列（weight_seq）配置，为每个特征生成对应的 ID 与权重列，并填充到输入属性字典。
        :param input_props: 全局输入属性字典，本函数会把每个加权特征对应的 ID/权重列的属性写回该字典。
        :param input_names_per_type: 按类型汇总的输入名称列表，本函数会把新生成的 ID/权重列名称追加到列表中。
        :return:
        """
        logging.info('Using weighted sequence features with the following configuration: %s' % self.weight_seq)
        input_names_per_type[WEIGHT_SEQ_KEY] = []
        for input_column_conf in self.weight_seq:
            if isinstance(input_column_conf, str):
                input_column_conf = {"name": input_column_conf}
            input_name = input_column_conf["name"]
            input_id_name, input_weight_name = input_name + "_value", input_name + "_weight"
            input_names_per_type[WEIGHT_SEQ_KEY].extend([input_id_name, input_weight_name])
            seq_max_length = self.seq_max_length_dict.get(input_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP))
            if "joint_name" in input_column_conf:
                raise ValueError("Joint encoding and KV features are incompatible. Please check the configuration.")
            max_index = self.max_index_dict.get(input_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP))
            self._set_input_props(None, WEIGHT_SEQ_ID_TYPE, input_id_name, seq_max_length, max_index,
                                  input_props)
            self._set_input_props(None, WEIGHT_SEQ_WEIGHT_TYPE, input_weight_name, seq_max_length, None,
                                  input_props)

    @staticmethod
    def _set_input_props(joint_name, input_column_type, input_name, seq_max_length, max_index, input_props):
        """
        向全局输入属性字典中写入单个特征列的元信息。
        :param joint_name: 联合编码名称。如果该列属于联合编码，则写入该名称；否则为 None。
        :param input_column_type: 列的类型标识，例如 WEIGHT_SEQ_ID_TYPE、WEIGHT_SEQ_WEIGHT_TYPE 等。
        :param input_name: 列的唯一名称，作为 input_props 的主键。
        :param seq_max_length: 序列最大长度（仅对序列型特征有效）。
        :param max_index: 特征的最大索引号（仅对离散 ID 型特征有效）。
        :param input_props: 全局输入属性字典，本函数会在其中新增或覆盖 input_name 对应的元信息。
        :return:
        """
        if input_name in input_props:
            raise ValueError("This feature %s appears repeatedly. Please check your configuration." % input_name)
        input_props[input_name] = {}
        input_props[input_name]["name"] = input_name
        input_props[input_name]["input_type"] = input_column_type
        input_props[input_name]["seq_max_length"] = seq_max_length
        input_props[input_name]["joint_name"] = joint_name
        input_props[input_name]["max_index"] = max_index

    def _get_feature_desc(self):
        """
        获取所有输入字段(特征，标签等)和对应的tf.io.FixedLenFeature对应的字典，FixedLenFeature指定了如何读取该字段，
        用于反序列化tfrecord文件，字典可以包括输入文件中的全部字段，也不需要关注顺序
        :return: 输入字段名称和tf.io.FixedLenFeature对象的字典
        """

        # 注意，对于交叉特征需要将特征名称中的“#”替换为“__"
        feature_desc = {}
        if self.weight_seq:
            self._get_weighted_feature_desc(feature_desc)
        for input_column_type, input_column_conf_list in self.input_column_conf.items():
            # 获取输入类型(sparse/dense..)默认的数据类型(int64,float32)
            default_data_type = DEFAULT_INPUT_TYPE_MAPPING.get(input_column_type)

            for input_column_conf in input_column_conf_list:
                if isinstance(input_column_conf, str):
                    input_column_conf = {"name": input_column_conf}
                input_name = input_column_conf.get("name")
                data_type = input_column_conf.get("data_type", default_data_type)
                fill_value = input_column_conf.get("fill_value")

                if not data_type:
                    raise ValueError("Invalid input type...")

                # label的序列长度并没有被保存在modelTrain.json文件中，需要特殊处理
                if input_column_type != "labels" and input_name != "column_id":
                    # 需要考虑对交叉特征的特殊处理，将“#"替换为"__"
                    seq_max_length = self.seq_max_length_dict.get(input_name.replace(CONFIG_CROSS_SEP,
                                                                                     ACTUAL_CROSS_SEP))
                else:
                    seq_max_length = input_column_conf.get("seq_max_length", 1)
                feature_desc[input_name.replace(CONFIG_CROSS_SEP, ACTUAL_CROSS_SEP)] = tf.io.FixedLenFeature(
                    dtype=data_type, shape=seq_max_length,
                    default_value=fill_value)
        return feature_desc

    def _get_weighted_feature_desc(self, feature_desc: Dict):
        """
        获取kv特征的feature_desc，kv类特征（即融合算法仓中对应weight_seq类特征）描述了不同`item `在`seq`中的权重分布情况。需要注意的是
        该特征会对应id和weight两个输入占位符。
        :param feature_desc: 最终返回的feature_desc
        :param weight_seq: kv特征的配置项
        :return:
        """
        for input_column_conf in self.weight_seq:
            if isinstance(input_column_conf, str):
                input_column_conf = {"name": input_column_conf}
            input_name = input_column_conf.get("name")
            input_id_name, input_weight_name = input_name + "_value", input_name + "_weight"
            input_id_dtype = input_column_conf.get("id_data_type", DEFAULT_INPUT_TYPE_MAPPING.get("kv_id_data_type"))
            input_weight_dtype = input_column_conf.get("weight_data_type",
                                                       DEFAULT_INPUT_TYPE_MAPPING.get("kv_weight_data_type"))
            seq_max_length = self.seq_max_length_dict.get(input_name)
            if not input_id_dtype or not input_weight_dtype:
                raise ValueError("Invalid input type is given for feature %s..." % input_name)
            if not seq_max_length:
                raise ValueError("Invalid sequence length is given for feature %s..." % input_name)
            feature_desc[input_id_name] = tf.io.FixedLenFeature(dtype=input_id_dtype, shape=seq_max_length)
            feature_desc[input_weight_name] = tf.io.FixedLenFeature(dtype=input_weight_dtype, shape=seq_max_length)

    def _get_dataset(self, file_list: List = None, data_type: str = None) -> tf.data.Dataset:
        """
        从给定的文件列表获取dataset，根据data_type不同对数据的处理方式会有所不同，例如是否需要shuffle等
        :param file_list:
        :param data_type:
        :return:
        """

        def paraller_interleave_func(x):
            return tf.data.TFRecordDataset(
                x,
                compression_type=self.compression_type,
                buffer_size=self.buffer_size,
                num_parallel_reads=self.num_parallel_calls or tf.data.AUTOTUNE
            )

        tf_data_file_list = tf.data.TFRecordDataset.from_tensor_slices(file_list)
        if self.parallel_load_method == "interleave":
            dataset = tf_data_file_list.prefetch(tf.data.AUTOTUNE).interleave(
                paraller_interleave_func,
                cycle_length=self.cycle_length or tf.data.AUTOTUNE,
                num_parallel_calls=self.num_parallel_calls or tf.data.AUTOTUNE
            ).prefetch(tf.data.AUTOTUNE)
        elif self.parallel_load_method == "parallel_interleave":
            dataset = tf_data_file_list.apply(
                tf.data.experimental.parallel_interleave(
                    paraller_interleave_func,
                    cycle_length=self.cycle_length,
                    sloppy=True if data_type == "train" else False,
                    buffer_output_elements=self.buffer_size,
                    prefetch_input_elements=self.prefetch_size
                )
            )
        else:
            raise ValueError("Invalid parallel_load_method...")

        if data_type == "train":
            dataset = dataset.shuffle(buffer_size=self.shuffle_buffer_size, seed=self.shuffle_seed)
        dataset = dataset.batch(self.batch_size, drop_remainder=self.cfg.get('drop_remainder', False))
        dataset = dataset.map(self._parse_example, num_parallel_calls=self.num_parallel_calls or tf.data.AUTOTUNE)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset

    def build(self, dataset_type_list: List, dataset_path_list: List = None):
        """
        获取在所有task处理过程中需要的所有dataset，需要已知所需datasets的文件路径
        :return: 字典形式返回的所有task处理过程中需要的datasets
        """
        datasets = []
        for index, dataset_type in enumerate(dataset_type_list):
            if dataset_path_list:
                file_list = self._get_tfrecord_file_list_from_path(dataset_path_list[index])
            else:
                logging.info('Loading TFRecords for %s from path %s', dataset_type, self.data_path[dataset_type])
                file_list = self._get_tfrecord_file_list_from_path(self.data_path[dataset_type])
                if dataset_type == 'test' and gv.TOTAL_CONFIG.get("predict", {}).get("is_use_model_version", False):
                    # 只有小时级推理场景
                    latest_period = get_latest_dataset_period(gv.TOTAL_CONFIG, self.date)
                    test_data_path = os.path.join(MTP_DATA_DIR, MTP_TASK_CONFIG.scene_name, MTP_TASK_CONFIG.model_id,
                                                  "data", latest_period, dataset_type)
                    file_list = self._get_tfrecord_file_list_from_path(test_data_path)
                logging.info("file_list is %s, ", file_list)
                logging.info("dataset_type is %s, ", dataset_type)
            dataset = self._get_dataset(file_list, dataset_type)
            datasets.append(dataset)
        return datasets

    def _parse_example(self, ser_data: tf.Tensor):
        """ 获取解析tfrecord数据文件的函数

        当前支持解析三种类型的数据：

        * 所有作为输入参与模型训练的特征
        * 所有模型训练需要的标签，可以包含多个，以字典的形式返回
        * 所有不作为模型输入，但是参与模型训练的特征，如样本权重等

        :param ser_data: 待解析的数据
        :return: 解析后的三类数据
        """
        examples = tf.io.parse_example(serialized=ser_data, features=self.feature_desc)

        labels = OrderedDict()
        label_names = self.input_names_per_type.get("labels", [])
        for label_name in label_names:
            labels[label_name] = examples.pop(label_name)

        extra_inputs = OrderedDict()
        extra_feature_names = self.input_names_per_type.get("extra_input", [])
        for extra_feature_name in extra_feature_names:
            extra_inputs[extra_feature_name] = examples.pop(extra_feature_name)

        return examples, labels, extra_inputs

    @staticmethod
    def _get_tfrecord_file_list_from_path(path: str = None):
        """ 从给定目录读取所有的tfrecord文件
        :param path: 文件目录
        :return: 目录下tfrecord文件的路径
        """
        files = []
        for file in os.listdir(path):
            if file.startswith('_') or file.startswith('.'):
                continue

            if file.endswith(".tfrecord.gz"):
                files.append(os.path.join(path, file))

        if not files:
            raise ValueError("input file is empty, please check if local file is empty or not")
        return files
