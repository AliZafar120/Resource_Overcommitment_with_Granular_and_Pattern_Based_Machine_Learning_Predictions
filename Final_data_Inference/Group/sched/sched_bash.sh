#!/bin/bash
#https://stackoverflow.com/questions/27708656/pass-command-line-arguments-via-sbatch
sbatch <<EOT
#!/bin/bash
#SBATCH --job-name=sched$2$1
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH -n 1
#SBATCH -t 2-00:00:00
#SBATCH -p gpu
#SBATCH --output=/p/cloudovercommit/code/prediction/Final_data_Inference/logs/sched$2$1.out
#SBATCH --error=/p/cloudovercommit/code/prediction/Final_data_Inference/logs/sched$2$1.err


module load anaconda3-2023.03
module load cuda-toolkit-11.7.0
module load cudnn-8.1.0_cuda11.x
conda activate /p/cloudovercommit/conda_envs/forecast
/p/cloudovercommit/conda_envs/forecast/bin/python /p/cloudovercommit/code/prediction/Final_data_Inference/Group/sched/inference.py $1 $2 1

exit 0
EOT 
