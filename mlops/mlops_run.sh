#!/bin/bash
# WiseAdsRec models training flow at MTP.

# Required params:
#   dataDir:
#        desc - data path, or dataset name
#   obsRoot:
#        desc - obs bucket root path
#   scenName:
#        desc - scenName, e.g., ocpc_uni, browser ...
#   modelId:
#        desc - model id, e.g., 63, 64 ...
#   step:
#        desc - excute steps ...
#        accept - train,predict,mcp,clean
#
# Optional params:
#    version:
#        default - not_use
#        desc - version of models, use same data but different config
#    useGpu:
#        default - 1
#        desc - How many GPUs used to train model
#    date:
#        default - "period"
#        desc - version of the train config file, may only used in dev environment

# ----------------- step 0 基础变量定义与赋值 -----------------

set -e
set -x

# 处理所有必选参数
if [ "$scenName" == "" ]; then
    echo "[ERROR] Invalid scenName"
    exit 1
fi
export scene_name=$scenName

if [ "$modelId" == "" ]; then
    echo "[ERROR] Invalid modelId"
    exit 1
fi
model_id=$modelId

if [ "$step" == "" ]; then
    echo "[ERROR] Invalid step"
    exit 1
fi
steps=$step

# 处理所有可选参数
if [ "$useGpu" != "" ]; then
    export gpu=$useGpu
else
    export gpu=1
fi

echo "Date is ${date}"
if [[ "$date" =~ ^[0-9]{8}$ ]]; then
    date=$date
else
    date=${period%-*}
fi
echo "Current Traing Period is ${date}"

echo "period is ${period}"
if [[ -z "$period" ]]; then
    period=${date}
else
    period=$period
fi
echo "Current Period is ${period}"

# 获取当前任务状态是否是增量训练，true表示增量类型任务，false表示非增量类型任务
is_incremental=False
task_type=full

# 设置sfps环境变量的值
if [ "$withSFPS" = "true" ]; then
    export sfps=true
else
    export sfps=false
fi


# reset 默认为 1，每次执行都会删除已有的模型重新进行相应步骤
reset=1

# 拼接与处理所需变量
dataLocalPath=$dataDir$scene_name/$model_id

wiseAdsRec=/opt/huawei/schedule-train/algorithm/
wiseAdsRecRefact=/opt/huawei/schedule-train/algorithm/refactor

if [ -d $wiseAdsRecRefact ]; then
  wiseAdsRec=$wiseAdsRecRefact
fi

if [ "$dataDirBeta" != "" ]; then
   wiseAdsRec=${dataDirBeta}/wiseadsrec_beta
fi

if [ "$version" == "not_use" ]; then
   export modelSavePath=$dataLocalPath/model
else
   export modelSavePath=$dataLocalPath/model/$version
fi

export modelVersion=$version
export featureResultPath=$dataLocalPath/model/$version/feature_report
export embeddingResultPath=$dataLocalPath/model/$version/emdedding_report
export logPath=$dataLocalPath/log/$version/$date
export configPath=$dataLocalPath/config/$version/$date
featureMapOldName=${date}_adrcm3-${scene_name}-feature-map.json
export featureMapPath=$dataLocalPath/config/$date/$featureMapOldName
modelSubDirName="modelfile.pb2"

export useNpuTraining=$useNpuTraining
if [ "$useNpuTraining" = "true" ]; then
    source $wiseAdsRec/mlops/npu_setup.sh
fi

# 执行训练或测试
command="python $wiseAdsRec/run.py \
                        --config_path /opt/huawei/schedule-train/algorithm/train.config
                        --date $date \
                        --gpu_device $gpu \
                        --step $step \
                        --scene_name $scenName
                        --version $version
                        --model_id $modelId
                        --period $period"
echo $command
$command

# ----------------- step 3 执行本地清理 -----------------
cleanTFRecordBefore=$(date -d "$date - $((dataReserveDays - 1)) day " +%Y%m%d)
cleanPBRelatedBefore=$(date -d "$date - $((outputReserveDays - 1)) day " +%Y%m%d)

function deleteLocalDir(){
    echo "*** we will remove all the local data partitioning before $2 ***"
    dir_names=`ls $1/`
    if [ $? -ne 0 ]
    then
        echo '*** the input dir does not exist, please check if it should be here ***'
    fi
    for dir in $dir_names
    do
        echo "---- checking dir: " $1"/"$dir
        dir_checked="${dir//[$'\t\r\n ']}"
        if [ -d "$1/$dir_checked" ] && [[ "$dir_checked" =~ ^[0-9]+$ ]] && [ "$2" -gt "$dir_checked" ]
        then
            echo "--- removing dir:" $1/$dir
            rm -rf $1/$dir_checked
        fi
    done
}

function clean
{
    if [ -z "$cleanTFRecordBefore" -o -z "$cleanPBRelatedBefore" ]; then
        echo "*** clean date is empty ***"
    else
        # 删除本地历史训练数据
        if [ -e "$dataLocalPath/data" ]; then
          deleteLocalDir $dataLocalPath/data $cleanTFRecordBefore
        fi

        # 删除本地历史配置文件数据
        if [ -e "$dataLocalPath/config" ]; then
          deleteLocalDir $dataLocalPath/config $cleanPBRelatedBefore
        fi

        # 删除历史训练日志数据
        if [ -e "$dataLocalPath/log" ]; then
          deleteLocalDir $dataLocalPath/log $cleanPBRelatedBefore
        fi

        # 删除本地历史模型
        if [ -e "$dataLocalPath/model" ]; then
          deleteLocalDir $dataLocalPath/model $cleanPBRelatedBefore
        fi

        # 删除本地带 version 的历史模型
        if [ "$version" != "not_use" ]; then
            deleteLocalDir $dataLocalPath/model/$version $cleanPBRelatedBefore
        fi

        if [ $? -ne 0 ]
        then
            echo "*** delete old files failed ***"
            exit 1
        fi

        LOGFILE=$dataLocalPath/log/$date/clean_success
        LOG_DIR=`dirname $LOGFILE`
        [ ! -d $LOG_DIR ] && mkdir -p $LOG_DIR
        touch "$dataLocalPath/log/$date/clean_success"

        echo "*** delete old files successfully ***"
    fi
}

if [[ $steps =~ clean ]]; then
    clean
fi

# ----------------- step 4 执行上传过程 -----------------
# 更新增量训练中config文件夹路径，确定增量model的文件夹路径
if [ $is_incremental = True ] && [ $task_type = "full" ]; then
    featureMapLocalDir=$dataLocalPath/config/$task_type
    modelLocalPath=$dataLocalPath/model/$version/$task_type
elif [ $is_incremental = True ] && [ $task_type = "incremental" ]; then
    featureMapLocalDir=$dataLocalPath/config/$task_type/$increDataVersion/$latestFullTrainVer
    modelLocalPath=$dataLocalPath/model/$version/$task_type/$increDataVersion/$latestFullTrainVer
else
    featureMapLocalDir=$dataLocalPath/config
    modelLocalPath=$dataLocalPath/model/$version
fi
modelOutputDir=/opt/huawei/schedule-train/output
dppFeatureConfigDir=/opt/huawei/schedule-train/algorithm/featureConfig

# featureMap 文件
featureMapOutputName=adrcm3-feature-map.featuremap
# 判断是否使用 featureMap 大小优化
use_featuremap_filter=false
echo "use_featuremap_filter is ${use_featuremap_filter}"
if [[ $use_featuremap_filter = True ]]; then
    cmdCopyFeatureMap="cp $featureMapLocalDir/$date/${version}_${date}_adrcm3-${scene_name}-feature-map.json $modelOutputDir/$featureMapOutputName"
    echo "cp FeatureMap from $featureMapLocalDir/$date/${version}_${date}_adrcm3-${scene_name}-feature-map.json to $modelOutputDir/$featureMapOutputName"
else
    cmdCopyFeatureMap="cp $featureMapLocalDir/$date/${date}_adrcm3-${scene_name}-feature-map.json $modelOutputDir/$featureMapOutputName"
    echo "cp FeatureMap from $featureMapLocalDir/$date/${date}_adrcm3-${scene_name}-feature-map.json to $modelOutputDir/$featureMapOutputName"
fi

# 拷贝seqMaxLenMap文件
cmdCopyseqMaxLenMap="cp $featureMapLocalDir/$date/seqMaxLenMap.json $modelOutputDir/seqMaxLenMap.json"

featureStorePath=feature_hash_tables/feature_map
featureMapOutputName4FeatureStore=online_feature_service_feature_map.json
cmdCopyFeatureMap4FeatureStore="cp $featureMapLocalDir/$date/$featureMapOutputName4FeatureStore $modelOutputDir/$featureStorePath/$featureMapOutputName4FeatureStore"

# 在线离散 文件
discreteFileLocalName=plain_model.txt
discreteFileOutputName=adrcm3-discrete.discrete
cmdCopyDiscreteFile="cp $featureMapLocalDir/$date/$discreteFileLocalName $modelOutputDir/$discreteFileOutputName"

# 保序回归 文件
correctFileOldName=${date}_adrcm3-${scene_name}-correct-ctr.json
correctFileOutputName=adrcm3-correct.correction
cmdCopyCorrectFile="cp $modelSavePath/$date/$correctFileOldName $modelOutputDir/$correctFileOutputName"

# 模型预测结果文件
cmdCopyResultFile="cp $modelSavePath/$date/result.txt $modelOutputDir/result.txt"

# dpp生成的模型特征集等文件，宽表特征集 模型特征集 组合配置 dcsdk
cmdCopyAssemblefeatureSet="cp $dppFeatureConfigDir/assembleFeatureSet.json $modelOutputDir/featureSetWideConfig.json"
cmdCopyModelfeatureSet="cp $dppFeatureConfigDir/modelFeatureSet.json $modelOutputDir/featureSetConfig.json"
cmdCopyfeatureMultiGroupConfig="cp $dppFeatureConfigDir/featureMultiGroupConfig.json $modelOutputDir/featureMultiGroupConfig.json"
cmdCopyDcsdk="cp ${dcsdk}wts_cloud_dcsdk.properties $modelOutputDir/"

function copyFile()
{
    echo "*** mcp $1 is: $2"
    $2
    if [ $? -ne 0 ]
    then
        echo "*** mcp $1 failed ***"
        exit 1
    else
        echo "*** mcp $1 successed ***"
        LOGFILE=$dataLocalPath/log/$date/${1}_success
        LOG_DIR=`dirname $LOGFILE`
        [ ! -d $LOG_DIR ] && mkdir -p $LOG_DIR
        touch $dataLocalPath/log/$date/${1}_success
    fi
}

function mcp
{
    # 增量训练中更新模型文件夹保存路径
    if [ $is_incremental = True ]; then
        modelSavePath=$modelSavePath/$task_type
        echo "modelSavePath is ${modelSavePath}"
    fi
    # 模型和 featuremap 等文件上传至 MEP
    if [ -f "$dataLocalPath/log/$date/copyFeatureMap_success" ] && [ -f "$dataLocalPath/log/$date/copyModel_success" ] && [ $reset -ne 1 ]; then
        echo "Model mcp successed already, then will skip model mcp"
    else

        # 定义save_group_rows_to_csv功能 CSV 文件的源路径和目标路径
        csvSourcePath="$dataLocalPath/model/$version/$date"
        csvTargetPath="$modelOutputDir/"

        fixedCsvFileName="save_group_rows_to_csv.csv"
        fixedCsvFilePath="$csvSourcePath/$fixedCsvFileName"

        if [ -f "$fixedCsvFilePath" ]; then
            mkdir -p "$csvTargetPath"
            echo "Copying fixed CSV file $fixedCsvFileName from $csvSourcePath to $csvTargetPath..."
            cp "$fixedCsvFilePath" "$csvTargetPath"
            echo "CSV file $fixedCsvFileName copied successfully."
        else
            echo "Fixed CSV file $fixedCsvFileName not found in $csvSourcePath."
        fi


        cmdMakeModelDir="mkdir -p $modelOutputDir/$modelSubDirName/"
        cmdCopyModel="cp -r $modelSavePath/$date/modelfile/* $modelOutputDir/$modelSubDirName/"
        echo "*** mcp cmdMakeModelDir is: ${cmdMakeModelDir}"
        $cmdMakeModelDir
        # 复制模型文件
        copyFile "copyModel" "$cmdCopyModel"
        # 复制onnx模型文件
        onnxPath="$modelSavePath/$date/modelfile.onnx"
        if [ -f "$onnxPath" ]; then
            cmdCopyOnnx="cp $onnxPath $modelOutputDir"
            copyFile "CopyONNXModel" "$cmdCopyOnnx"
        else
            echo "onnx model does not exist"
        fi

        if [ "$outputEventsForTensorboard" = "true" ]
        then
          if [ -d "$modelSavePath/$date/checkpoint/eval" ]; then
            cmdCopyEvalEvents="cp -r $modelSavePath/$date/checkpoint/eval $modelOutputDir/eval"
            copyFile "CopyEvalEvents" "$cmdCopyEvalEvents"
          fi
          cmdCopyTrainEvents="cp $modelSavePath/$date/checkpoint/event* $modelOutputDir/"
          # 复制Events文件，用于tensorboard展示
          # copyFile "CopyTrainEvents" "$cmdCopyTrainEvents"
        fi

        # 若使用SFPS，调整Embedding文件位置
        if [[ "$sfps" = true ]]
        then
            CMD1="mv $modelOutputDir/$modelSubDirName/*.properties $modelOutputDir"
            CMD2="mv $modelOutputDir/$modelSubDirName/embedding_table_*/* $modelOutputDir"
            CMD3="rm -r $modelOutputDir/$modelSubDirName/embedding_table_*"
            echo "*** CMD1: $CMD1 ***"
            echo "*** CMD2: $CMD2 ***"
            echo "*** CMD4: $CMD3 ***"
            $CMD1
            $CMD2
            $CMD3
            echo "*** mv embedding file ***"
        else
            echo "*** no SFPS Embedding file ***"
        fi
        # 复制featuremap文件
        copyFile "copyFeatureMap" "$cmdCopyFeatureMap"
        # 复制seqMaxLen文件
        copyFile "copyseqMaxLenMap" "$cmdCopyseqMaxLenMap"

        # 按需复制online_feature_service_feature_map文件
        if [ -f $featureMapLocalDir/$date/$featureMapOutputName4FeatureStore ]
        then
            mkdir -p $modelOutputDir/$featureStorePath
            copyFile "CopyFeatureMap4FeatureStore" "$cmdCopyFeatureMap4FeatureStore"
        else
            echo "*** no online_feature_service_feature_map.json***"
        fi

        # 按需复制在线离散文件
        if [ -f $featureMapLocalDir/$date/$discreteFileLocalName ]
        then
            copyFile "copyDiscreteFile" "$cmdCopyDiscreteFile"
        else
            echo "*** no discrete file ***"
        fi

        # 按需复制保序回归文件
        if [ -f $modelSavePath/$date/$correctFileOldName ]
        then
            copyFile "copyCorrectFile" "$cmdCopyCorrectFile"
        else
            echo "*** no correct file ***"
        fi

        # 按需复制展示结果文件
        if [ -f "$modelSavePath"/"$date"/result.txt ]
        then
            copyFile "cmdCopyResultFile" "$cmdCopyResultFile"
        else
            echo "*** no result.txt file ***"
        fi

        # 复制 DPP 相关文件
        # 宽表特征集是一个冗余配置项，去除不影响线上取特征
        if [ -f $dppFeatureConfigDir/assembleFeatureSet.json ]
        then
            echo "*** Duplicate configuration item 'assembleFeatureSet.json' found, delete it!***"
            copyFile "copyAssemblefeatureSet" "$cmdCopyAssemblefeatureSet"
        fi
        copyFile "copyModelfeatureSet" "$cmdCopyModelfeatureSet"
        copyFile "copyfeatureMultiGroupConfig" "$cmdCopyfeatureMultiGroupConfig"

        # 按需复制 dscdk
        if [ -f ${dcsdk}wts_cloud_dcsdk.properties ]
        then
            copyFile "copyDcsdk" "$cmdCopyDcsdk"
        else
            echo "*** no dcsdk file ***"
        fi

    fi
}

if [[ $steps =~ mcp ]]; then
    mcp
fi