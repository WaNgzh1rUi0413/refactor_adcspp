import argparse
import logging
import os
import re
from typing import List, Tuple

USE_NPU = False

from utils import global_variables as gv
from utils.config.config_utils import get_cfg_from_file
from utils.easydict import EasyDict
from utils.logger import set_logger


def parse_args() -> Tuple[argparse.Namespace, List[str]]:
    """
    解析命令行参数，返回解析的Namespace实例与未识别参数
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config_path', '--configPath', dest='config_path', type=str, help='path to config file')
    parser.add_argument('--date', type=str, default='', help='running period')
    parser.add_argument('--gpu_device', '--gpuDevice', '--useGpu', dest='gpu_device', type=str, default='')
    parser.add_argument('--step', type=str, default='', help='steps to run, separated by - or ,')
    parser.add_argument('--scene_name', '--sceneName', '--scenName', dest='scene_name', default='', type=str)
    parser.add_argument('--version', default='not_use', type=str)
    parser.add_argument('--model_id', '--modelId', dest='model_id', default='', type=str)
    parser.add_argument('--period', type=str, default='', help='period')
    return parser.parse_known_args()


def parse_step_override(raw_step: str) -> List[str]:
    if not raw_step:
        return []
    return [s.strip() for s in re.split(r'[\s,\-]+', raw_step) if s.strip()]


def main(cfg: EasyDict) -> None:
    """
    入口函数
    :param cfg: EasyDict, 运行配置
    """
    from tasks.pipeline_builder import PipelineBuilder

    pipeline = PipelineBuilder.build(cfg)
    pipeline.run()


def query_and_set_gpu() -> int:
    """
    设置GPU按需分配内存
    """
    import tensorflow as tf

    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # 设置为按需分配内存
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as rte:
            # 内存增长设置必须在程序启动时进行
            logging.error("Error: %s", rte)
    return len(gpus)


if __name__ == '__main__':
    import json

    USE_NPU = os.environ.get('useNpuTraining', 'false') == 'true'
    if USE_NPU:
        try:
            # 需要在导入tf之前执行，避免有tf op/tensor未迁移到NPU
            import npu_device as npu
            # 默认设置Device 0为计算设备
            npu.open().as_default()
        except Exception as e:
            logging.error('Set NPU failed. Error message:\n%s', e)
            logging.warning('Use CPU for training.')
        else:
            logging.warning('Use NPU for training.')

    args, unknown_args = parse_args()
    cfg = get_cfg_from_file(args.config_path, merge_default=False)

    set_logger(cfg.run.log_level)
    num_gpus = query_and_set_gpu()

    # 命令行中的step会覆盖config中配置的step
    if args.step:
        parsed_steps = parse_step_override(args.step)
        if parsed_steps:
            cfg.run.steps = parsed_steps

    cfg.run.num_device = num_gpus
    cfg.run.num_used_device = int(args.gpu_device) if str(args.gpu_device).isdigit() else args.gpu_device
    cfg.run.use_npu = USE_NPU
    # 根据 steps 动态确定写入哪个 section（predict 或 generation_predict）
    _predict_step = None
    for _step in cfg.run.steps:
        if _step.lower() in ('predict', 'generation_predict', 'adcsp_flow_predict'):
            _predict_step = _step
            break
    if _predict_step and _predict_step in cfg:
        cfg[_predict_step].model_id = args.model_id
        cfg[_predict_step].date = args.date
        cfg[_predict_step].period = args.period

    if unknown_args:
        logging.warning('Ignore unknown cli args from platform: %s', unknown_args)

    logging.info('Total config is %s', json.dumps(cfg, indent=4))
    gv.TOTAL_CONFIG = cfg
    gv.MTP_TASK_CONFIG.set_value(args.date, args.version, args.scene_name, args.model_id)
    logging.info('MTP_TASK_CONFIG is %s', gv.MTP_TASK_CONFIG)
    main(cfg)
