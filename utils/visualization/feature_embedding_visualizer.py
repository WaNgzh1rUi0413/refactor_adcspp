import os
from typing import Callable, Optional, Tuple, Dict
import logging

import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import tensorflow as tf

from utils.global_variables import RANDOM_SEED, PATH_CONFIG
from utils.io import get_specified_feature_map_dict


class FeatureEmbeddingVisualizer:
    """
    特征表示可视化工具，用于可视化网络的中间层输出
    """

    def __init__(self, model: tf.keras.Model, max_samples: int = 50000, n_components: int = 2, perplexity: int = 30,
                 n_iter: int = 1000, filter_cond: Dict = None, sampling_rate: float = 1, label_column: str = 'label',
                 file_name: str = "tsne.pdf", fig_conf: Dict = None, use_pca: bool = True, pca_dim: int = 20,
                 group_conf: Dict = None):
        """
        :param model: 已训练的Keras模型
        :param max_samples: 最大采样数
        :param n_components: 降维后保留的维度
        :param perplexity: 表示每个点的 “邻居数量” 的对数期望，平衡局部与全局结构
        :param n_iter: 控制迭代次数，影响算法是否收敛
        :param filter_cond: 测试集过滤条件
        :param sampling_rate: 测试集采样率
        :param label_column: 标签列的名字
        :param file_name: 图表保存文件名
        :param fig_conf: 图表显示相关配置，如图大小等
        :param use_pca: 是否使用pca做预处理
        :param pca_dim: 是否pca压缩的维度
        :param group_conf: 分组配置
        """
        self.model = model
        self.max_samples = max_samples
        self.n_components = n_components
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.filter_cond = filter_cond
        self.sampling_rate = sampling_rate
        self.label_column = label_column
        self.output_path = os.path.join(PATH_CONFIG.visualization_file_path, file_name)
        self.fig_conf = fig_conf
        self.use_pca = use_pca
        self.pca_dim = pca_dim
        self.allowed_tensors = {}
        self.group_conf = group_conf
        self.file_name = file_name

        # 设置随机种子
        tf.random.set_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

    def _feature_mask(self, features: Dict[str, tf.Tensor]) -> tf.Tensor:
        """基于字典条件的TensorFlow过滤函数
        :param features: 输入特征字典
        :return: keep_mask，bool类型tensor，每一条样本是否需要保留
        """
        keep_mask = tf.ones(tf.shape(list(features.values())[0])[0], dtype=tf.bool)

        for feature_name, allowed_values in self.filter_cond.items():
            if feature_name in features:
                # 检查特征值是否在允许列表中
                feature_values = features[feature_name]

                # 得到transform后的特征值
                if self.allowed_tensors.get(feature_name) is None:
                    featuremap_dict = get_specified_feature_map_dict(feature_name)
                    allowed_values = [featuremap_dict.get(v) for v in allowed_values]
                    allowed_tensor = tf.convert_to_tensor(allowed_values, dtype=feature_values.dtype)
                    allowed_tensor = tf.expand_dims(allowed_tensor, axis=0)
                    self.allowed_tensors[feature_name] = allowed_tensor
                else:
                    allowed_tensor = self.allowed_tensors[feature_name]

                # 创建掩码
                feature_mask = tf.reduce_any(tf.equal(feature_values, allowed_tensor), axis=-1)
                keep_mask = tf.logical_and(keep_mask, feature_mask)

        return keep_mask

    def _feature_extract(self, test_dataset: tf.data.Dataset) -> Tuple[tf.Tensor, tf.Tensor, Dict[str, tf.Tensor]]:
        """
        流式处理测试集，支持实时过滤和采样
        :param test_dataset:  测试集
        :return: features: 特征提取后的特征表示, labels：对应的标签
        """
        all_features = []
        all_labels = []
        samples_collected = 0
        group_columns = {key: [] for key in self.group_conf.keys()}

        # 遍历数据集
        for batch_data, batch_labels, _ in test_dataset:
            # 初始化基础掩码为全True
            batch_label = batch_labels[self.label_column] if isinstance(batch_labels, dict) else batch_labels
            base_mask = tf.ones(tf.shape(list(batch_data.values())[0])[0], dtype=tf.bool)

            # 应用数据过滤
            if self.filter_cond is not None:
                data_mask = self._feature_mask(batch_data)
                base_mask = tf.logical_and(base_mask, data_mask)

            # 应用随机采样（合并掩码）
            if self.sampling_rate < 1.0:
                batch_size = tf.shape(list(batch_data.values())[0])[0]
                random_values = tf.random.uniform((batch_size,), seed=RANDOM_SEED)
                sample_mask = random_values < self.sampling_rate
                base_mask = tf.logical_and(base_mask, sample_mask)

            # 应用合并后的掩码
            batch_data = {name: data[base_mask] for name, data in batch_data.items()}
            batch_label = batch_label[base_mask] if batch_label is not None else None

            # 检查是否有剩余样本
            current_batch_size = tf.shape(list(batch_data.values())[0])[0]
            if current_batch_size == 0:
                continue

            # 检查是否达到最大样本数
            if samples_collected + current_batch_size > self.max_samples:
                take_size = self.max_samples - samples_collected
                if take_size <= 0:
                    break

                batch_data = {name: data[:take_size] for name, data in batch_data.items()}
                batch_label = batch_label[:take_size] if batch_label is not None else None
                current_batch_size = take_size

            # 更新已收集样本数
            samples_collected += current_batch_size

            # 只对过滤和采样后的样本进行特征提取
            batch_features = self.model(batch_data, training=False)["feature_embedding_visualizer_input"]

            # 保存当前批次
            all_features.append(batch_features)
            all_labels.append(batch_label)

            for group_name in self.group_conf.keys():
                group_columns[group_name].append(batch_data[group_name])

            # 检查是否达到最大样本数
            if samples_collected >= self.max_samples:
                break

        # 合并特征和标签
        merged_features = tf.concat(all_features, axis=0)
        merged_labels = tf.concat(all_labels, axis=0)
        for group_name, group_tensor_list in group_columns.items():
            group_columns[group_name] = tf.concat(group_tensor_list, axis=0)
        return merged_features, merged_labels, group_columns

    def apply_tsne(self, features: np.ndarray) -> np.ndarray:
        """
        对提取的特征应用t-SNE降维

        :param features: 特征数组
        :return: features_2d: 降维后的二维特征
        """
        logging.info(f"Start t-SNE dimensionality reduction, the number of samples is: {len(features)}")

        if features.ndim > 2:
            # 压缩所有大小为 1 的维度
            features = np.squeeze(features)

        if self.use_pca:
            features = PCA(n_components=self.pca_dim).fit_transform(features)

        # 应用t-SNE
        tsne = TSNE(
            n_components=self.n_components,
            random_state=RANDOM_SEED,
            perplexity=self.perplexity,
            n_iter=self.n_iter
        )

        features_2d = tsne.fit_transform(features)
        logging.info("t-SNE dimensionality reduction finished.")

        return features_2d

    def visualize(self, features_2d: np.ndarray, labels: np.ndarray = None, output_path: str = None,
                  title: str = "all samples"):
        """
        可视化t-SNE结果
        :param features_2d: 二维特征
        :param labels: 标签数组
        :param output_path: 图表文件保存路径
        :param title: 图表标题
        """
        # 不要把这条导入语句放到文件头，因为部分镜像缺失matplotlib
        import matplotlib.pyplot as plt

        self.fig_conf = {} if self.fig_conf is None else self.fig_conf
        plt.figure(figsize=tuple(self.fig_conf.get("figsize", [10, 8])))

        # 有标签的情况
        unique_labels = np.unique(labels)

        if len(unique_labels) <= 10:
            # 分类数较少时使用离散颜色
            scatter = plt.scatter(
                features_2d[:, 0],
                features_2d[:, 1],
                c=labels,
                cmap=plt.cm.get_cmap(self.fig_conf.get("cmap", "viridis"), len(unique_labels)),
                s=self.fig_conf.get("point_size", 30),
                alpha=self.fig_conf.get("alpha", 0.7),
                edgecolor='w',
                linewidth=self.fig_conf.get("linewidth", 0.5)
            )
            plt.colorbar(scatter, ticks=unique_labels)

        plt.title(title, fontsize=self.fig_conf.get("title_fontsize", 14))
        plt.xlabel("t-SNE Dimension 1", fontsize=self.fig_conf.get("fontsize", 12))
        plt.ylabel("t-SNE Dimension 2", fontsize=self.fig_conf.get("fontsize", 12))
        plt.grid(self.fig_conf.get("grid_alpha", 0.3))

        if not output_path:
            raise ValueError("Invalid output path...")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=self.fig_conf.get("dpi", 0.3), bbox_inches='tight')
        logging.info(f"The visualization results file has been saved to: {self.output_path}")

    def run(self, test_dataset: tf.data.Dataset):
        """
        运行完整的t-SNE可视化流程
        :param test_dataset: 测试集
        """
        # 提取特征并应用过滤和采样
        features, labels, group_column = self._feature_extract(test_dataset)
        features = tf.squeeze(features)
        # 应用t-SNE降维
        features_2d = self.apply_tsne(features.numpy())
        # 可视化结果
        self.visualize(features_2d, labels.numpy(), self.output_path)

        # 对结果做分组的可视化
        for group_name, group_values in self.group_conf.items():
            featuremap_dict = get_specified_feature_map_dict(group_name)
            for group_value in group_values:
                mask = tf.equal(group_column[group_name], featuremap_dict.get(group_value))
                mask = tf.squeeze(mask)
                filtered_group_tensor = tf.boolean_mask(group_column[group_name], mask)
                if filtered_group_tensor.shape[0] > 0:
                    group_features_2d = self.apply_tsne(features[mask].numpy())
                    output_path = os.path.join(PATH_CONFIG.visualization_file_path,
                                               "_".join([group_name, group_value, self.file_name]))
                    self.visualize(group_features_2d, labels[mask].numpy(), output_path,
                                   " ".join([group_name, group_value]))
