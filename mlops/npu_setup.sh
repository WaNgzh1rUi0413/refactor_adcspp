#!/bin/bash
echo "================================= NPU SCRIPT ==============================================="


echo "================================= Ascend-driver-version ==============================================="
cat /usr/local/Ascend/driver/version.info
echo "================================= Ascend-driver-version ==============================================="

# 否则可能找不到部分依赖包
export PYTHONPATH=$PYTHONPATH:/usr/local/dependencies
# 否则不能import acl包
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64
export LD_PRELOAD=$LD_PRELOAD:/usr/local/python3/lib/python3.7/site-packages/sklearn/__check_build/../../scikit_learn.libs/libgomp-d22c30c5.so.1.0.0
    

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/tfplugin/set_env.sh

echo "================================= Ascend Info ==============================================="
cat /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info
echo "================================= Ascend Info ==============================================="


echo "==================================== pip start ========================================="

pip install --no-cache-dir --no-deps ruamel.yaml==0.17.21
pip install --no-cache-dir --no-deps astunparse==1.6.3
pip install --no-cache-dir --no-deps clang==5.0
pip install --no-cache-dir --no-deps google-pasta==0.2.0
pip install --no-cache-dir --no-deps idna==2.10
pip install --no-cache-dir --no-deps Keras==2.6.0
pip install --no-cache-dir --no-deps Keras-Preprocessing==1.1.2
pip install --no-cache-dir --no-deps keras_applications==1.0.8
pip install --no-cache-dir --no-deps Markdown==3.3.4
pip install --no-cache-dir --no-deps MarkupSafe==2.0.1
pip install --no-cache-dir --no-deps opt-einsum==3.3.0
pip install --no-cache-dir --no-deps wrapt==1.12.1
pip install --no-cache-dir --no-deps charset-normalizer==2.0.4
pip install --no-cache-dir --no-deps google-auth==1.35.0
pip install --no-cache-dir --no-deps google-auth-oauthlib==0.4.6
pip install --no-cache-dir --no-deps Werkzeug==2.0.3
pip install --no-cache-dir --no-deps cffi==1.14.5
pip install --no-cache-dir --no-deps xlrd==1.2.0
pip install --no-cache-dir --no-deps pyyaml==5.4.1
pip install --no-cache-dir --no-deps openpyxl==3.0.10
pip install --no-cache-dir --no-deps tkintertable==1.3.3
pip install --no-cache-dir --no-deps tqdm==4.62.3
pip install --no-cache-dir --no-deps tensorboard-plugin-wit==1.8.1
pip install --no-cache-dir --no-deps tensorboard==2.6.0
pip install --no-cache-dir --no-deps tensorboard-data-server==0.6.1

pip config list
pip config set global.index-url http://pip.modelarts.private.com/repository/pypi/simple
pip config set global.timeout 120
pip config set global.trusted-host pip.modelarts.private.com
pip config list

echo "==================================== pip list ========================================="
pip list


echo "================================= export ACLNN_CACHE_LIMIT=100000 ==============================================="

if test -z "${ASCEND_GLOBAL_LOG_LEVEL}"; then
    export ASCEND_GLOBAL_LOG_LEVEL=1       # 日志级别常用 1 INFO级别; 3 ERROR级别
fi
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export HOST_CACHE_CAPACITY=20

export TF_CPP_MIN_LOG_LEVEL=0
export HCCL_CONNECT_TIMEOUT=1800

export JOB_ID=10086        # 训练任务ID，用户自定义，仅支持大小写字母，数字，中划线，下划线。不建议使用以0开始的纯数字
export ASCEND_DEVICE_ID=0  # 指定昇腾AI处理器的逻辑ID，单卡训练也可不配置，默认为0，在0卡执行训练
export RANK_ID=0           # 指定训练进程在集合通信进程组中对应的rank标识序号，单卡训练固定配置为0
export RANK_SIZE=1         # 指定当前训练进程对应的Device在本集群大小，单卡训练固定配置为1

CANN_INSTALL_PATH_CONF='/etc/Ascend/ascend_cann_install.info'
DEFAULT_CANN_INSTALL_PATH="/usr/local/Ascend/"
CANN_INSTALL_PATH="/usr/local/Ascend/"

export HCCL_WHITELIST_DISABLE=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

python -V
# 测试 TensorFlow
python -c "import tensorflow as tf; print(tf.__version__)"
python -c "import npu_device as npu"
echo "================================= NPU SCRIPT DONE ==============================================="