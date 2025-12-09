import pandas as pd
from glob import glob
import os
import sys
import collections
import subprocess


step=20
for i in range(0,int(5000/step)+1-step,step):
    p=subprocess.Popen(["bash", "/p/cloudovercommit/code/prediction/Final_data_Inference/Group/sched/sched_bash.sh", str(i),str(i+step)] , stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    print(machine)
    p=subprocess.Popen(["bash", "/p/cloudovercommit/code/prediction/Final_data_Inference/Group/sched/sched_warm_bash.sh", str(i),str(i+step)] , stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    print(machine)
    p=subprocess.Popen(["bash", "/p/cloudovercommit/code/prediction/Final_data_Inference/Group/util/util_bash.sh", str(i),str(i+step)] , stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    print(machine)
    p=subprocess.Popen(["bash", "/p/cloudovercommit/code/prediction/Final_data_Inference/Group/util/util_warm_bash.sh", str(i),str(i+step)] , stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    print(machine)