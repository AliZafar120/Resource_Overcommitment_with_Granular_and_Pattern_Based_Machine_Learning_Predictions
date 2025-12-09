import os
import datetime
import lzma
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import sys
import statistics
import pickle
import lzma
from tslearn.clustering import TimeSeriesKMeans

mpl.rcParams['figure.figsize'] = (8, 6)
mpl.rcParams['axes.grid'] = False


def remove_level_index(data):
  for x in ["level_0","index"]:
    if(x in data.columns):
      data=data.drop([x],axis=1)
  return data

clusters=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/train_combine_util_grp_data/cluster_cpu_mem_6.pkl")

sess = tf.compat.v1.Session()
tf.compat.v1.keras.backend.set_session(sess)
clusterdata_tags={1:"a",2:"b",3:"c",4:"d",5:"e",6:"f",7:"g",8:"h"}
clusterdata_cell=clusterdata_tags[int(sys.argv[3])]
file1 = open('/p/cloudovercommit/output/processing_stepwise/sorted_machine_ids/sorted_'+clusterdata_cell+'.txt', 'r')
Lines = sorted(set(map(int, file1.readlines())))
machine_ids = Lines[int(sys.argv[1]):int(sys.argv[2])]
not_exist=[]


max_min = pd.DataFrame()
def create_singlerow(sim_time):
    data=pd.DataFrame(columns=[ 'simulated_time',
                   'priority', 'scheduling_class', 'page_cache_memory',
                   'cycles_per_instruction', 'memory_accesses_per_instruction',
                   'avg_cpu_usage', 'avg_memory_usage', 'max_cpu_usage',
                   'max_memory_usage', 'assigned_memory', 'p0_cpu_usage', 'p98_cpu_usage',
                   'memory_limit', 'cpu_limit', 'tasks', 'usage'])
    data.loc[0]=[sim_time]+[0 for i in range(len(data.columns)-1)]
    return data


def dataframefillvalues(type,data):
    global columns
    global num_features
    if(num_features):
        num_features=len(data.columns)
        columns=data.columns
    if(len(data)==0):
        data=pd.DataFrame(columns=['simulated_time',
                   'priority', 'scheduling_class', 'page_cache_memory',
                   'cycles_per_instruction', 'memory_accesses_per_instruction',
                   'avg_cpu_usage', 'avg_memory_usage', 'max_cpu_usage',
                   'max_memory_usage', 'assigned_memory', 'p0_cpu_usage', 'p98_cpu_usage',
                   'memory_limit', 'cpu_limit', 'tasks', 'usage'])
        data.loc[0] =  [str(0)]+[0 for i in range(len(data.columns)-1)]    
    if(type=="input"):
        if(int(len(data))<24):
            for i in range(24 - len(data)):
                data.loc[-1] =  [str(float(data.iloc[0]["simulated_time"])-1)]+[0 for i in range(len(data.columns)-1)]
                data.index = data.index + 1
                data = data.sort_index()
    elif(type=="output"):
        if(len(data)<288):
            for i in range(288 - len(data)):
                data.loc[len(data)] =  [str(float(data.iloc[-1]["simulated_time"])+1)]+[0 for i in range(len(data.columns)-1)]
    

    data.insert(0,'week_cos',0.0)
    data.insert(0,'week_sin',0.0)
    data["simulated_time"]=data["simulated_time"].astype(float)
    data["week_cos"]=np.cos(2 * np.pi * (((data['simulated_time'])%(7*288))/(7*288)))
    data["week_sin"]=np.sin(2 * np.pi * (((data['simulated_time'])%(7*288))/(7*288)))

    for column_name in data.columns:
        data[column_name] = data[column_name].apply(lambda x: (x - max_min["u_all"]["min"][column_name]) / (max_min["u_all"]["max"][column_name] - max_min["u_all"]["min"][column_name]))

    #print(data.columns)
    return data

Xs, Ys,uxa_25, uya_25, uxa_50, uya_50,uxa_75,uya_75, uxa_100, uya_100=[],[],[],[],[],[],[],[],[],[]
data_path = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_combine_util_grp_data"
def transform_to_target_cpu_mem(data):
    data = data[:, :,  [10,17]]
    return data


def create_sequences_for_future(X, in_steps=24,out_steps=288):
    print("Here")
    times=sorted(list(X.simulated_time.unique()))
    #len(times)-out_steps
    for i in range(in_steps-1,len(times)-out_steps):
        print(i)

        try:
            # if("u_all" not in max_min.keys()):
            #     max_min["u_all"] = {"min": {x: 0 for x in df.drop(["range","simulated_machine","unique_id","simulated_time"],axis=1).columns},
            #                     "max": {x: df.groupby("simulated_time").sum()[x].max() for x in df.drop(["range","simulated_machine","unique_id","simulated_time"],axis=1).columns}}
            unique_ids=X[X["simulated_time"]==times[i]]["unique_id"].unique()
            inputs=X[(X["simulated_time"]>=times[i-in_steps+1]) & (X["simulated_time"]<=times[i])]
            inputs=inputs[inputs["unique_id"].apply(lambda x: x in unique_ids)].sort_values("simulated_time")

            id_dict=dict()
            id_dict[0]=[]
            id_dict[1]=[]
            id_dict[2]=[]
            id_dict[3]=[]
            id_dict[4]=[]
            id_dict[5]=[]
            

            for id in unique_ids:
                x=inputs[inputs['unique_id'] == id].sort_values("simulated_time")
                for i in range(24-int(len(x))):
                    x.loc[-1] = [str(float(x.iloc[0]["simulated_time"])-1)]+[0 for i in range(len(x.columns)-1)]
                    x.index = x.index + 1
                    x = x.sort_index()
                # print(x[["max_memory_usage","usage"]])
                # print("Here2")
                #ux_25= pd.concat([ux_25, x], ignore_index=True)
                x['max_memory_usage']= x[['max_memory_usage','memory_limit']].min(axis=1)
                x['usage']= x[['usage','cpu_limit']].min(axis=1)
                x["mem_util"]=x["max_memory_usage"]/x["memory_limit"]
                x["cpu_util"]=x["usage"]/x["cpu_limit"]
                x=x.fillna(0)
                try:
                    tasks_uniqe_values.append(x[["mem_util","cpu_util"]][:24])
                except Exception as e:
                    exc_type, exc_obj, exc_tb = sys.exc_info()
                    fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
                    print(exc_type, fname, exc_tb.tb_lineno)
                    sys.exit()
            #print()
        except:
            print("Nothing")
            
tasks_uniqe_values=[]
print(not_exist)
for machine in machine_ids:
    if(os.path.exists("/p/cloudovercommit/output/clusterdata_a/train_combine_util_grp_data/"+str(machine_ids.index(machine))+".xz")):
        tasks_uniqe_values=list(np.load(lzma.open("/p/cloudovercommit/output/clusterdata_a/train_combine_util_grp_data/"+str(machine_ids.index(machine))+".xz", "rb")))
        continue
    print("Executing for machine "+str(machine))
    # if(os.path.exists(data_path+'/u_150/out/'+str(machine)+"_u_150.xz")):
    #     print("Exits "+str(machine))
    #     continue
    file_path="/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/"+"unpack_vm_samples/"+str(machine)+"-00000-of-00001.parquet"
    if(os.path.exists(file_path)):
        df=pd.read_parquet(file_path)
    else:
        try:
            df=pd.read_parquet("/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/"+"vm_samples/"+str(machine)+"-00000-of-00001.parquet")
        except:
            not_exist.append(machine)
            continue
        df=pd.merge(df,df['sample'].apply(pd.Series),left_index=True,right_index=True).drop('sample',axis=1)
        df=pd.merge(df,df['info'].apply(pd.Series),left_index=True,right_index=True).drop('info',axis=1)
        df=pd.merge(df,df['metrics'].apply(pd.Series),left_index=True,right_index=True).drop('metrics',axis=1)
        df=pd.merge(df,df['abstract_metrics'].apply(pd.Series),left_index=True,right_index=True).drop('abstract_metrics',axis=1)
        df.to_parquet(file_path)
    #df["simulated_time"]=df["start_time"]

    df["usage"]= df[['max_cpu_usage','cpu_limit']].min(axis=1)
    df=df.drop(['time',
        'machine_id', 'alloc_collection_id', 'alloc_instance_index','instance_index',
        'collection_type', 'start_time', 'end_time', 'p10_cpu_usage', 'p20_cpu_usage',
        'p30_cpu_usage', 'p40_cpu_usage','p50_cpu_usage', 'p60_cpu_usage',
        'p70_cpu_usage', 'p80_cpu_usage', 'p90_cpu_usage', 'p91_cpu_usage',
        'p92_cpu_usage', 'p93_cpu_usage', 'p94_cpu_usage', 'p95_cpu_usage',
        'p96_cpu_usage', 'p97_cpu_usage', 'p99_cpu_usage','limit'],axis=1)

    df=df.drop(['collection_id','random_sample_cpu_usage','sample_rate'],axis=1)
    #df=df.drop(['unique_id'],axis=1)
    if('event_time' in df.columns):
        df=df.drop(['event_time'],axis=1)


    df["tasks"]=1

    df["simulated_time"]=df["simulated_time"]/300000000
    df= df[[c for c in df if c not in ['usage']]
        + ['usage']]
    df["range"]= df["usage"]/df["cpu_limit"]
    columns=[]
    num_features=0
    uniq_t=sorted(list(df["simulated_time"].unique()))
    df=df[df["simulated_time"]<uniq_t[int(len(uniq_t)*0.30)]]
    try:
        create_sequences_for_future(df)
        np.save(lzma.open("/p/cloudovercommit/output/clusterdata_a/train_combine_util_grp_data/"+str(machine_ids.index(machine))+".xz","wb"), tasks_uniqe_values)
    except Exception as e:
        exc_type, exc_obj, exc_tb = sys.exc_info()
        fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
        print(exc_type, fname, exc_tb.tb_lineno)
        #sys.exit()

max_clusters = 15
    #k_range = range(2, max_clusters)
wcss = []  # Within-cluster sum of squares
print(tasks_uniqe_values)
kmeans = TimeSeriesKMeans(n_clusters=6, metric="euclidean", random_state=0)
kmeans.fit(np.array(tasks_uniqe_values))
wcss.append(kmeans.inertia_)
kmeans.to_pickle(
    "/p/cloudovercommit/output/clusterdata_a/train_combine_util_grp_data/cluster_cpu_mem_6.pkl")
