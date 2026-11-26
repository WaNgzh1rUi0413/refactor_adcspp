import json
import logging
import os
from utils import global_variables as gv
from utils.config.constants import MTP_DATA_DIR
from utils.global_variables import MTP_TASK_CONFIG


def get_latest_train_model_path(default_path):
    logging.info("start to get latest model version, default_path is: %s", default_path)
    version_file = os.path.join(gv.PATH_CONFIG.model_version_path, "model_version.csv")
    if not os.path.exists(version_file):
        logging.info("model version file is not exist, return default_path: %s", default_path)
        return default_path
    try:
        with open(version_file, 'r', encoding='utf-8') as file:
            json_str = file.readline().strip()
            if json_str and len(json_str) > 2:
                version_data = json.loads(json_str)
                sorted_model_days = sorted(version_data.keys())
                logging.info("sorted_keys is %s", sorted_model_days)
                latest_model_path = version_data[sorted_model_days[-1]]
                logging.info("get latest model path is %s", latest_model_path)
                return latest_model_path

    except Exception as e:
        logging.error(f'load model version file error info: {e}')

    return default_path


def get_latest_model_and_test_dataset(run_period, latest_sorted_model_day):
    run_period = run_period.replace('-', '')
    period_pt_d = run_period[:8]
    period_pt_h = run_period[:10]
    if period_pt_d <= latest_sorted_model_day:
        logging.info("return period_pt_h: %s", period_pt_h)
        return period_pt_h
    for pt_h in range(int(latest_sorted_model_day + '23'), int(latest_sorted_model_day + '00'), -1):
        if os.path.exists(os.path.join(MTP_DATA_DIR, MTP_TASK_CONFIG.scene_name, MTP_TASK_CONFIG.model_id,
                                       "data", str(pt_h))):
            logging.info("return pt_h: %s", str(pt_h))
            return str(pt_h)

    logging.info("return latest_sorted_model_day is %s", latest_sorted_model_day + '23')
    return latest_sorted_model_day + '23'


def get_latest_dataset_period(cfg, default_period):
    run_period = cfg.get("predict", {}).get("period", '')
    logging.info("run_period is: %s", run_period)
    if not run_period:
        logging.info("run_period is not exist, return default_period: %s", default_period)
        return default_period

    version_file = os.path.join(gv.PATH_CONFIG.model_version_path, "model_version.csv")
    if not os.path.exists(version_file):
        logging.info("model version file is not exist, return default_period: %s", default_period)
        return default_period

    try:
        with open(version_file, 'r', encoding='utf-8') as file:
            json_str = file.readline().strip()
            if json_str and len(json_str) > 2:
                version_data = json.loads(json_str)
                latest_sorted_model_day = sorted(version_data.keys())[-1]
                logging.info("latest sorted_model_days is %s", latest_sorted_model_day)
                return get_latest_model_and_test_dataset(run_period, latest_sorted_model_day)

    except Exception as e:
        logging.error(f'load model version file error info: {e}')

    return default_period


def get_hour_period(cfg, default_date):
    # 小时推理时，保存路径改成小时
    period = cfg.get("predict", {}).get("period", '')
    if period:
        return period.replace('-', '')[:10]
    return default_date
