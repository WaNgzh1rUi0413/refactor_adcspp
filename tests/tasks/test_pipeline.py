import copy

from utils.ut_utils import clear_synth_data
from tasks import pipeline


def test_custom_pipeline(custom_pipeline_cfg):
    """
    测试完整流水线是否能通过
    :param custom_pipeline_cfg: EasyDict, 在conftest中定义
    """
    clear_synth_data()
    cfg = copy.deepcopy(custom_pipeline_cfg)
    # 流水线级测试需要合成TFRecord
    cfg.use_synth_data = True
    adsrec_pipeline = pipeline.AdsRecPipeline(cfg, cfg.run.steps)
    assert adsrec_pipeline.is_built
    assert len(adsrec_pipeline.tasks) == len(cfg.run.steps)

    adsrec_pipeline.run()


def test_predict_only_pipeline(custom_pipeline_cfg):
    """
    测试单独运行predict是否可以通过
    :param custom_pipeline_cfg: EasyDict, 在conftest中定义
    """
    clear_synth_data()
    cfg = copy.deepcopy(custom_pipeline_cfg)
    # 流水线级测试需要合成TFRecord
    cfg.use_synth_data = True
    adsrec_pipeline = pipeline.AdsRecPipeline(cfg, ['train'])
    adsrec_pipeline.run()

    # TFRecord已生成，关闭开关
    cfg.use_synth_data = False
    adsrec_pipeline = pipeline.AdsRecPipeline(cfg, ['predict'])
    adsrec_pipeline.run()
