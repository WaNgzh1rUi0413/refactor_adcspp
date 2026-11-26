#!/bin/bash
echo "Start PPSADXBidStrategyService build process"
set -ex
set -o pipefail

#先cd到脚本所在路径，再实现其他处理逻辑，否则该脚本执行会依赖脚本执行的路径
basepath=$(cd `dirname $0`; pwd)
cd $basepath

cd ..

#以下脚本开始实现业务具体的编译逻辑

#code commit limit 500 rows
if [[ ${codehubMergeRequestDescription} != "" ]]; then
  cd $WORKSPACE/PPSADXBidStrategyService/script
  source ./checkaddline.sh
fi

cd $WORKSPACE/PPSADXBidStrategyService/refactor

## 手动指定压缩包的版本号
version="3.4.67.108"
dateTime=`date "+%Y%m%d%H%M%S"`
if [[ $MyProjectReleaseVersion != ""  ]];then
    version=$MyProjectReleaseVersion
    cd ${WORKSPACE}/PPSADXBidStrategyService/refactor
      suffix=$MyProjectReleaseVersion"_"$dateTime
    if  [[  $? != 0 ]];then
    	echo "git tag failed"
        exit 1
    fi
fi
echo "version:"$version


if [ x"$version" != x ];then
  versionNum="$version."$dateTime
else
  versionNum="1.0.1-release."$dateTime
fi


if [ x"$version" != x ];then
  zipName="PPSADXBidStrategyService_refactor_$version.zip"
fi

root_dir=$WORKSPACE/PPSADXBidStrategyService


zip -r $WORKSPACE/PPSADXBidStrategyService/${zipName}  * -x 'README.md'

echo versionNumber=${versionNumber} > ${WORKSPACE}/env.list

FILEPATH=$WORKSPACE/PPSADXBidStrategyService/${zipName}
echo FILEPATH=${FILEPATH} >> ${WORKSPACE}/env.list

if [ x'$version' != x ];then
  realVersionNumber=$version
else
  realVersionNumber="1.0.1"
fi

echo realVersionNumber=${realVersionNumber} >> ${WORKSPACE}/env.list

if [[ $MyProjectReleaseVersion != ""  ]];then
  echo "PACKAGE_TYPE=Release" >>  ${WORKSPACE}/env.list
else
  echo "PACKAGE_TYPE=Snapshot" >>  ${WORKSPACE}/env.list
fi

echo "SERVICE_NAME=PPSADXBidStrategyService" >>  ${WORKSPACE}/env.list

echo SERVICE_VERSION=${versionNum} >>  ${WORKSPACE}/env.list
cat ${WORKSPACE}/env.list

echo "
{
    \"type\": \"software\",
    \"scope\": \"apkad\",
    \"name\": \"PPSADXBidStrategyService\",
    \"version\": \"${versionNum}\",
    \"playbook\": {
        \"scope\": \"common\",
        \"name\": \"app-install\",
        \"version\": \"1.0.0\"
    }
} " > ${WORKSPACE}/package.json


#record service info
SERVICE_ID=151501ec60fa4f20964113a97217d3e4
echo "{
    \"service\":\"PPSADXBidStrategyService\",
    \"serviceID\":\"${SERVICE_ID}\",
    \"version\":\"${versionNum}\"
} " > ${WORKSPACE}/clouddrag.json

cd ${WORKSPACE}
zip  $FILEPATH clouddrag.json
zip  $FILEPATH package.json

bash ${WORKSPACE}/Script/clouddragon/build2.0/service/getPackageInfo.sh "PPSADXBidStrategyService" "${zipName}"   "" "" "PPSADXBidStrategyService"

if [ $MyProjectReleaseVersion != "" ];then
tagname="PPSADXBidStrategyService_${versionNum}"
echo tagname=${tagname} >> ${WORKSPACE}/buildInfo.properties
fi
