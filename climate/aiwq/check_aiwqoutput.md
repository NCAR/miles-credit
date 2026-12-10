## This file documents the cron job and where the output files from the AIWQ are saved:

Log File: 
vi /glade/derecho/scratch/kjmayer/aiwq_gen2/cron/YYYYMMDD_ep69.done 

GEFS Data: 
/glade/derecho/scratch/kjmayer/aiwq_gen2/gefs/gefs.YYYYMMDD/00

Unsubmitted Forecasts: 
/glade/derecho/scratch/kjmayer/aiwq_gen2/products/YYYYMMDD/ep69_tf32/

Submitted Forecast Log: 
cat /glade/derecho/scratch/kjmayer/aiwq_gen2/products/YYYYMMDD/ep69_tf32/SUBMITTED_NSFNCAR_subCESMulator.txt

Submitted Forecasts: 
/glade/derecho/scratch/kjmayer/CREDIT_runs/AIWQ_init/CREDIT_runs_realtime/submitted_forecasts

## To view/edit Cron Job:
ssh kjmayer@cron.hpc.ucar.edu
crontab -e

If submission doesn't go through, run:
cd /glade/work/kjmayer/research/AIWQ_subCESMulator/Gen2_Submission/miles-credit
qsub -v INIT=YYYY-MM-DD,TAG=ep69_tf32,CODE=$PWD -o /glade/derecho/scratch/kjmayer/aiwq_gen2/logs/ climate/aiwq/pbs/submit.pbs