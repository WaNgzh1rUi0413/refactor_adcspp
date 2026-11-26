----------------------------------------------------------------------------------------------------------
-- @File Name: ads_bid_landscape_forecast_support_fund_ds
-- @Copyright:(C)Huawei Technology Co.,Ltd.1998-2025.All rights reserved.
-- @Purpose:每日转结更新金额
-- @Describe:每日转结更新金额
-- @input:ads_bid_landscape_forecast_support_fund_ledger_hm
-- @output:ads_bid_landscape_forecast_support_fund_ds
-- @Version:3.4.66.110
-- @Author:x30065701
-- @Create:2025082700
-- @Modify:
-----------------------------------------------------------------------------------------------------------
use
pps;
set
spark.app.name=ads_bid_landscape_forecast_support_fund_ds;
insert
overwrite table pps.ads_bid_landscape_forecast_support_fund_ds partition (pt_d = '$date')
SELECT dsp_id, available_support_fund
FROM (
  SELECT
    dsp_id,
    rsf + total_support_fund as available_support_fund,
    ROW_NUMBER() OVER (
      PARTITION BY dsp_id
      ORDER BY reltime DESC, pt_h DESC
    ) AS rn
  FROM pps_dspperfm.ads_bid_landscape_forecast_support_fund_ledger_hm
WHERE pt_h between '$last_date00' and '$last_date23'
) x
WHERE x.rn = 1;

