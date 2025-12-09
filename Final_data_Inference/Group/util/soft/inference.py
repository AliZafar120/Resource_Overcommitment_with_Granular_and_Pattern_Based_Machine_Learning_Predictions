import os
import datetime

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import sys
import statistics
import pickle
from tslearn.clustering import TimeSeriesKMeans



mpl.rcParams['figure.figsize'] = (8, 6)
mpl.rcParams['axes.grid'] = False


u_25_k=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/kmeans_clusters/elbow_k_util/u_25/cluster.pkl")
u_50_k=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/kmeans_clusters/elbow_k_util/u_50/cluster.pkl")
u_75_k=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/kmeans_clusters/elbow_k_util/u_75/cluster.pkl")
u_100_k=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/kmeans_clusters/elbow_k_util/u_100/cluster.pkl")
u_all_k=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/kmeans_clusters/elbow_k_util/u_all/cluster.pkl")




def remove_level_index(data):
  for x in ["level_0","index"]:
    if(x in data.columns):
      data=data.drop([x],axis=1)
  return data


sess = tf.compat.v1.Session()
tf.compat.v1.keras.backend.set_session(sess)
# physical_devices = tf.config.experimental.list_physical_devices('GPU')
# assert len(physical_devices) > 0, "Not enough GPU hardware devices available"
# config = tf.config.experimental.set_memory_growth(physical_devices[0], True)

clusterdata_tags={1:"a",2:"b",3:"c",4:"d",5:"e",6:"f",7:"g",8:"h"}
clusterdata_cell=clusterdata_tags[int(sys.argv[3])]
file1 = open('/p/cloudovercommit/output/processing_stepwise/sorted_machine_ids/sorted_'+clusterdata_cell+'.txt', 'r')
Lines = sorted(set(map(int, file1.readlines())))
machine_ids = Lines[int(sys.argv[1]):int(sys.argv[2])]
not_exist=[]
num_features=0

def get_num_features():
    #print(pd.read_pickle('./traindata/u_25/inp/'+str(machine_ids[0])+"_u_25.pkl")[0].columns)
    # return len(pd.read_pickle('./traindata/u_25/inp/'+str(machine_ids[0])+"_u_25.pkl")[0].columns)
    return 18
print(get_num_features())
max_min = pd.read_parquet("/p/cloudovercommit/output/clusterdata_a/train_util_grp_data/max_min_train_data_machine.parquet")

class Attention(tf.keras.layers.Layer):
    def __init__(self, units):
        super(Attention, self).__init__()
        self.W = tf.keras.layers.Dense(units, activation='relu')
        self.V = tf.keras.layers.Dense(1)

    def call(self, inputs):
            # Compute attention scores
        score = tf.nn.tanh(self.W(inputs))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)

            # Apply attention weights to input
        context_vector = attention_weights * inputs
        context_vector = tf.reduce_sum(context_vector, axis=1)

        return context_vector

def denorm(normvalue,max_min_data,column):
   return normvalue*(max_min_data["u_all"]["max"][column]-max_min_data["u_all"]["min"][column])+max_min_data["u_all"]["min"][column]

   
def dataframefillvalues(type,data, k_model):
    global columns
    global num_features
    if(num_features):
        num_features=len(data.columns)
        columns=data.columns
    
    if(len(data)<24):
        for i in range(24 - len(data)):
            data.loc[-1] = [0 for i in range(len(data.columns))]
            data.index = data.index + 1
            data = data.sort_index()

    #print("error")
    print(data.columns)
    try:
        data.insert(0,'week_cos',0.0)
        data.insert(0,'week_sin',0.0)
        data["simulated_time"]=data["simulated_time"].astype(float)
        print(data.columns)
        data["week_cos"]=np.cos(2 * np.pi * (((data['simulated_time'])%(7*288))/(7*288)))
        data["week_sin"]=np.sin(2 * np.pi * (((data['simulated_time'])%(7*288))/(7*288)))
    except:
        pass
    for column_name in data.columns:
        data[column_name] = data[column_name].apply(lambda x: (x - max_min["u_all"]["min"][column_name]) / (max_min["u_all"]["max"][column_name] - max_min["u_all"]["min"][column_name]))
    
    #print("Not error")
    print(data.columns)
    data=data[['week_sin', 'week_cos', 
                   'priority', 'scheduling_class', 'page_cache_memory',
                   'cycles_per_instruction', 'memory_accesses_per_instruction',
                   'avg_cpu_usage', 'avg_memory_usage', 'max_cpu_usage',
                   'max_memory_usage', 'assigned_memory', 'p0_cpu_usage', 'p98_cpu_usage',
                   'memory_limit', 'cpu_limit', 'tasks', 'usage']]
    #print(data.shape)
    k_m=k_model.cluster_centers_[k_model.predict(np.array([data]))].reshape(24,-1)
    #print(k_model.cluster_centers_[k_model.predict(np.array([data]))])
    #print(k_m.reshape(24,-1))
    print(k_m.shape)    
    return np.concatenate((data,k_m ), axis=0)

Xs, Ys,uxa_25, uya_25, uxa_50, uya_50,uxa_75,uya_75, uxa_100, uya_100=[],[],[],[],[],[],[],[],[],[]



def create_new_row(sim_time):
    data=pd.DataFrame(columns=['simulated_time', 'priority', 'scheduling_class', 'page_cache_memory',
       'cycles_per_instruction', 'memory_accesses_per_instruction',
       'avg_cpu_usage', 'avg_memory_usage', 'max_cpu_usage',
       'max_memory_usage', 'assigned_memory', 'p0_cpu_usage', 'p98_cpu_usage',
       'memory_limit', 'cpu_limit', 'tasks', 'usage'])
    data.loc[0]=[str(sim_time)]+[0 for i in range(len(data.columns)-1)]
    return data

def create_sequences_for_future(X, in_steps=24,out_steps=288):
    #print("insidie")
    lstm_units = 32
    attention_units = 32
    num_features=get_num_features()
    s_0_model = tf.keras.Sequential([
        #tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(out_steps * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([out_steps, num_features])
    ])

    s_1_model = tf.keras.Sequential([
        #tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(out_steps * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([out_steps, num_features])
    ])

    s_2_model = tf.keras.Sequential([
        #tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(out_steps * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([out_steps, num_features])
    ])

    s_3_model = tf.keras.Sequential([
        #tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(out_steps * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([out_steps, num_features])
    ])

    s_all_model = tf.keras.Sequential([
        #tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(out_steps * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([out_steps, num_features])
    ])



    s_0_model.load_weights("/p/cloudovercommit/output/clusterdata_a/train_model/util/25_or_kc_pin_all")
    s_1_model.load_weights('/p/cloudovercommit/output/clusterdata_a/train_model/util/50_or_kc_pin_all')
    s_2_model.load_weights('/p/cloudovercommit/output/clusterdata_a/train_model/util/75_or_kc_pin_all')
    s_3_model.load_weights('/p/cloudovercommit/output/clusterdata_a/train_model/util/100_or_kc_pin_all')
    s_all_model.load_weights("/p/cloudovercommit/output/clusterdata_a/train_model/util/all_or_kc_pin_all")


    
    output=pd.DataFrame()
    times=sorted(list(X.simulated_time.unique()))
    for i in range(in_steps-1,len(times)-out_steps):
        print(times[i])
        try:
            # if("u_all" not in max_min.keys()):
            #     max_min["u_all"] = {"min": {x: 0 for x in df.drop(["range","simulated_machine","unique_id","simulated_time"],axis=1).columns},
            #                     "max": {x: df.groupby("simulated_time").sum()[x].max() for x in df.drop(["range","simulated_machine","unique_id","simulated_time"],axis=1).columns}}
            unique_ids=X[X["simulated_time"]==times[i]]["unique_id"].unique()
            inputs=X[(X["simulated_time"]>=times[i-in_steps+1]) & (X["simulated_time"]<=times[i])]
            #print(inputs.columns)
            inputs=inputs[inputs["unique_id"].apply(lambda x: x in unique_ids)].sort_values("simulated_time")

            try:
                ux_25=inputs[inputs["range"].apply(lambda x:  x <=0.25)].sort_values("simulated_time").drop(["range","simulated_machine","unique_id"],axis=1).groupby("simulated_time").sum().reset_index()
                if(ux_25.empty):
                        ux_25=create_new_row(times[i])
            except:
                ux_25=create_new_row(times[i])

            try:
                ux_50 = inputs[inputs["range"].apply(lambda x: x>0.25 and x <= 0.50)].sort_values("simulated_time").drop(["range","simulated_machine","unique_id"],axis=1).groupby("simulated_time").sum().reset_index()
                if(ux_50.empty):
                        ux_50=create_new_row(times[i])
            except:
                ux_50=create_new_row(times[i])
            
            try:
                ux_75 = inputs[inputs["range"].apply(lambda x: x>0.5 and x <= 0.75)].sort_values("simulated_time").drop(["range","simulated_machine","unique_id"],axis=1).groupby("simulated_time").sum().reset_index()
                if(ux_75.empty):
                        ux_75=create_new_row(times[i])
            except:
                ux_75=create_new_row(times[i])
            try:
                ux_100 = inputs[inputs["range"].apply(lambda x: x>0.75 and x <= 1.00)].sort_values("simulated_time").drop(["range","simulated_machine","unique_id"],axis=1).groupby("simulated_time").sum().reset_index()
                if(ux_100.empty):
                        ux_100=create_new_row(times[i])
            except:
                ux_100=create_new_row(times[i])

            inputs=inputs.drop(["simulated_machine","unique_id"],axis=1).groupby("simulated_time").sum().reset_index().drop(["range"],axis=1)

            print("here")
            try:
                u_25_tasks=ux_25.iloc[-1]["tasks"]
            except:
                u_25_tasks=0

            try:
                u_50_tasks=ux_50.iloc[-1]["tasks"]
            except:
                u_50_tasks=0
            try:
                u_75_tasks=ux_75.iloc[-1]["tasks"]
            except:
                u_75_tasks=0
            try:
                u_100_tasks=ux_100.iloc[-1]["tasks"]
            except:
                u_100_tasks=0

            try:
                inputs_tasks=inputs.iloc[-1]["tasks"]
            except:
                inputs_tasks=0


            try:
                u_25_cpu_limit=ux_25.iloc[-1]["cpu_limit"]
            except:
                u_25_cpu_limit=0
            
            try:  
                u_50_cpu_limit=ux_50.iloc[-1]["cpu_limit"]
            except:
                u_50_cpu_limit=0
            
            try:
                u_75_cpu_limit=ux_75.iloc[-1]["cpu_limit"]
            except:
                u_75_cpu_limit=0
            
            try:
                u_100_cpu_limit=ux_100.iloc[-1]["cpu_limit"]
            except:
                u_100_cpu_limit=0
            try:
                inputs_cpu_limit=inputs.iloc[-1]["cpu_limit"]
            except:
                inputs_cpu_limit=0

            try:
                u_25_memory_limit=ux_25.iloc[-1]["memory_limit"]
            except:
                u_25_memory_limit=0
            try:
                u_50_memory_limit=ux_50.iloc[-1]["memory_limit"]
            except:
                u_50_memory_limit=0

            try:
                u_75_memory_limit=ux_75.iloc[-1]["memory_limit"]
            except:
                u_75_memory_limit=0
            try:
                u_100_memory_limit=ux_100.iloc[-1]["memory_limit"]
            except:
                u_100_memory_limit=0
            try:
                inputs_memory_limit=inputs.iloc[-1]["memory_limit"]
            except:
                inputs_memory_limit=0


            print("after")        


            #print("input details")
            #print(inputs.columns)
            #print(s_0_model(np.array([np.array(dataframefillvalues("input",ux_25).drop(["simulated_time"],axis=1))])))
            ux_25=np.array(s_0_model(np.array([np.array(dataframefillvalues("input",ux_25,u_25_k))])))
            mx_25=ux_25[:,:,10][0]
            ux_25=ux_25[:,:,-1][0]
            mx_25=[denorm(x, max_min, "max_memory_usage") for x in mx_25]
            ux_25=[denorm(x, max_min, "usage") for x in ux_25]
            print(25)
            
            ux_50=np.array(s_1_model(np.array([np.array(dataframefillvalues("input",ux_50,u_50_k))])))
            mx_50=ux_50[:,:,10][0]
            ux_50=ux_50[:,:,-1][0]
            mx_50=[denorm(x, max_min, "max_memory_usage") for x in mx_50]
            ux_50=[denorm(x, max_min, "usage") for x in ux_50]
            
            
            print(50)
            ux_75=np.array(s_2_model(np.array([np.array(dataframefillvalues("input",ux_75,u_75_k))])))
            mx_75=ux_75[:,:,10][0]
            ux_75=ux_75[:,:,-1][0]
            mx_75=[denorm(x, max_min, "max_memory_usage") for x in mx_75]
            ux_75=[denorm(x, max_min, "usage") for x in ux_75]
            print(75)
            ux_100=np.array(s_3_model(np.array([np.array(dataframefillvalues("input",ux_100,u_100_k))])))
            mx_100=ux_100[:,:,10][0]
            ux_100=ux_100[:,:,-1][0]
            mx_100=[denorm(x, max_min, "max_memory_usage") for x in mx_100]
            ux_100=[denorm(x, max_min, "usage") for x in ux_100]
            print(100)
            inputs=np.array(s_all_model(np.array([np.array(dataframefillvalues("input",inputs,u_all_k))])))
            mx_inp=inputs[:,:,10][0]
            inputs=inputs[:,:,-1][0]
            mx_inp=[denorm(x, max_min, "max_memory_usage") for x in mx_inp]
            inputs=[denorm(x, max_min, "usage") for x in inputs]
            print("all")
            new_row={"simulated_time":times[i],"ux_25":ux_25,"ux_50":ux_50,"ux_75":ux_75,"ux_100":ux_100,"all":inputs, 
                     "mx_25":mx_25, "mx_50":mx_50,"mx_75":mx_75,"mx_100":mx_100,"mall":mx_inp,
                     
                     "ux_25_task":u_25_tasks,"ux_50_task":u_50_tasks,"ux_75_task":u_75_tasks,"ux_100_task":u_100_tasks,"all_task":inputs_tasks,
                     "ux_25_c_l":u_25_cpu_limit,"ux_50_c_l":u_50_cpu_limit,"ux_75_c_l":u_75_cpu_limit,"ux_100_c_l":u_100_cpu_limit,"all_c_l":inputs_cpu_limit,
                     "ux_25_m_l":u_25_memory_limit,"ux_50_m_l":u_50_memory_limit,"ux_75_m_l":u_75_memory_limit,"ux_100_m_l":u_100_memory_limit,"all_m_l":inputs_memory_limit
                     
                     
                     
                     }
            output=pd.concat([output, pd.DataFrame([new_row])], ignore_index=True)

        except Exception as e:
            print(e)
            #sys.exit()
    
    with open('/bigtemp/mzw2cu/output/grpresult/soft_result/all/util/'+str(machine)+".pkl", 'wb') as f:
        pickle.dump(output, f)



for machine in machine_ids:
    print("Executing for machine "+str(machine))
    if(os.path.exists('/bigtemp/mzw2cu/output/grpresult/soft_result/all/util/'+str(machine)+".pkl")):
        continue
    file_path="/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/"+"unpack_vm_samples/"+str(machine)+"-00000-of-00001.parquet"
    df=pd.read_parquet(file_path)
    #print(1)
    #df["simulated_time"]=df["start_time"]

    df["usage"]= df[['max_cpu_usage','cpu_limit']].min(axis=1)
    df=df.drop(['time', 
        'machine_id', 'alloc_collection_id', 'alloc_instance_index','instance_index',
        'collection_type', 'start_time', 'end_time', 'p10_cpu_usage', 'p20_cpu_usage',
        'p30_cpu_usage', 'p40_cpu_usage','p50_cpu_usage', 'p60_cpu_usage',
        'p70_cpu_usage', 'p80_cpu_usage', 'p90_cpu_usage', 'p91_cpu_usage',
        'p92_cpu_usage', 'p93_cpu_usage', 'p94_cpu_usage', 'p95_cpu_usage',
        'p96_cpu_usage', 'p97_cpu_usage', 'p99_cpu_usage','limit'],axis=1)

    df=df.drop(['collection_id','random_sample_cpu_usage', 'sample_rate'],axis=1)
    #df=df.drop(['unique_id'],axis=1)
    if('event_time' in df.columns):
        df=df.drop(['event_time'],axis=1)
    #print(2)

    df["tasks"]=1

    df["simulated_time"]=df["simulated_time"]/300000000
    
    df["range"]= df["usage"]/df["cpu_limit"]
    df= df[[c for c in df if c not in ['usage']]
        + ['usage']]
    
    columns=[]
    num_features=0
    uniq_t=sorted(list(df["simulated_time"].unique()))
    #print(4)
    #df=df[df["simulated_time"]>uniq_t[int(len(uniq_t)*0.75)]]
    
    try:
        create_sequences_for_future(df)
    except Exception as e:
        print(e)


