import io

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.compat.v1.keras.backend as K
import os
import  pyarrow as pa
import glob

config = tf.compat.v1.ConfigProto(log_device_placement=True)
config.gpu_options.allow_growth = True
session = tf.compat.v1.Session(config=config)
import sys

from tslearn.clustering import TimeSeriesKMeans
k_cpu=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/kmeans_clusters/elbow_k/cluster_cpu_10.pkl")
k_mem=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/kmeans_clusters/elbow_k/cluster_mem_10.pkl")

K.set_session(session)


data_path = "/p/cloudovercommit/output/clusterdata_a/train_vmlv_data"


def _MinutesToMicroseconds(x):
    return (x / (60 * 1_000_000)) * 60 * 1_000_000


os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def write_to_file(dict_list, file_path):
    with open(file_path, 'a') as f:
        for item in dict_list:
            for key, value in item.items():
                f.write(key + " " + str(value) + '\n')
            f.write("\n\n")
        f.close()




def max_min_calculation(max_min_df, data):
    if ("min" not in max_min_df.keys()):
        max_min_df["min"] = {x: data[x].min() for x in data.columns}
    else:
        max_min_df["min"] = {x: min(max_min_df["min"][x], data[x].min()) for x in
                             data.drop(["unique_id", "simulated_time"], axis=1).columns}
    if ("max" not in max_min_df.keys()):
        max_min_df["max"] = {x: data[x].max() for x in data.drop(["unique_id"], axis=1).columns}
    else:
        max_min_df["max"] = {x: max(max_min_df["max"][x], data[x].max()) for x in
                             data.drop(["unique_id", "simulated_time"], axis=1).columns}
    return max_min_df


def normalize(max_min, data):
    for x in ['simulated_time', 'unique_id', 'sample_rate', 'limit', "p50_cpu_usage", "simulated_machine",
              "event_time"]:
        if (x in data.columns):
            data = data.drop([x], axis=1)
    for column_name in data.columns:
        if (column_name == "collection_id"):
            data[column_name] = data[column_name].apply(
                lambda x: (x - max_min["min"][column_name]) / (sys.maxsize - max_min["min"][column_name]))
            continue
        data[column_name] = data[column_name].apply(
            lambda x: (x - max_min["min"][column_name]) / (max_min["max"][column_name] - max_min["min"][column_name]))
    return data


def denorm(normvalue, max_min_data, column):
    return normvalue * (max_min_data["max"][column] - max_min_data["min"][column]) + max_min_data["min"][column]


clusterdata_tags = {1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f", 7: "g", 8: "h"}
clusterdata_cell = clusterdata_tags[int(sys.argv[3])]
file1 = open('/p/cloudovercommit/output/processing_stepwise/sorted_machine_ids/sorted_'+clusterdata_cell+'.txt',
             'r')
Lines = sorted(set(map(int, file1.readlines())))
machine_ids = Lines[int(sys.argv[1]):int(sys.argv[2])]
not_exist = []
num_features = 0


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


OUT_STEPS = 288
input_size = 24
num_features = 1
lstm_units = 32
attention_units = 32

max_min = pd.read_pickle(data_path+os.path.sep+"max_min.pkl")


bi_attention_mse_cpu = tf.keras.Sequential([
    #tf.keras.layers.Input(shape=(input_size, num_features,)),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
    Attention(attention_units),
    tf.keras.layers.Dense(OUT_STEPS * num_features,
                          kernel_initializer=tf.initializers.zeros()),
    tf.keras.layers.Reshape([OUT_STEPS, num_features])
])

bi_attention_mse_cpu.load_weights(
    '/bigtemp/mzw2cu/output/vm_dataset/vm/cpu_soft_mse_all')

bi_attention_mse_mem = tf.keras.Sequential([
    #tf.keras.layers.Input(shape=(input_size, num_features,)),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
    Attention(attention_units),
    tf.keras.layers.Dense(OUT_STEPS * num_features,
                          kernel_initializer=tf.initializers.zeros()),
    tf.keras.layers.Reshape([OUT_STEPS, num_features])
])

bi_attention_mse_mem.load_weights(
    '/bigtemp/mzw2cu/output/vm_dataset/vm/mem_soft_mse_datagen_all')


def transform_to_target_cpu(data):
    data = data[:, :,  [16]]
    return data

def transform_to_target_mem(data):
    data = data[:, :,  [10]]
    return data

def remove_nan(ux_array,last_element):
    # Calculate the transformed data

    # Replace NaN values in ux_array with the last_element
    ux_array = np.where(np.isnan(ux_array), last_element, ux_array)
    
    return ux_array


def test_phase(df, machine):
    output_288 = pd.DataFrame(columns=["simulated_time", "unique_id", "usage","max_memory_usage", "task", "is_cold", "limit"])
    times = sorted(list(df.simulated_time.unique()))
    for i in range(input_size - 1, len(times) - OUT_STEPS):
        print(i/(len(times) - OUT_STEPS))
        # t=uniq_t.index(group)
        # print(df[df["simulated_time"]==times[i]])
        unique_ids = list(df[df["simulated_time"] == times[i]]["unique_id"].unique())
        print(times[i])
        count = 0
        for a_vm in unique_ids:
            prev_2hr_data = df[(df["unique_id"] == a_vm) & (df["simulated_time"] >= times[i - input_size + 1]) & (
                        df["simulated_time"] <= times[i])].copy()
            prev_2hr_data = prev_2hr_data[['week_sin', 'week_cos', 'priority', 'scheduling_class',
       'page_cache_memory', 'cycles_per_instruction',
       'memory_accesses_per_instruction', 'avg_cpu_usage', 'avg_memory_usage',
       'max_cpu_usage', 'max_memory_usage', 'assigned_memory', 'p0_cpu_usage',
       'p98_cpu_usage', 'memory_limit', 'cpu_limit', 'usage']]
            pred_val = None
            is_cold = 0
            if (len(prev_2hr_data) < 24):
                is_cold = 1
                for j in range(24 - int(len(prev_2hr_data))):
                    prev_2hr_data.loc[-1] = [0 for n in range(len(prev_2hr_data.columns))]
                    prev_2hr_data.index = prev_2hr_data.index + 1
                    prev_2hr_data = prev_2hr_data.sort_index()
            # print(df[(df["unique_id"]==a_vm) & (df["simulated_time"]==times[i])].reset_index())
            # print(a_vm)
            # print(times[i])
            # print(df[(df["unique_id"]=="395307696456-1049") & (df["simulated_time"]==6719)])
            limit = \
            df[(df["unique_id"] == a_vm) & (df["simulated_time"] == times[i])].reset_index()["cpu_limit"].values[0]
            # print("limit is " +str(limit))
            #prev_2hr_data = normalize(max_min, prev_2hr_data)
            #print(np.array(prev_2hr_data))
            #print("Here")
            cpu_inp=transform_to_target_cpu(np.array([np.array(prev_2hr_data)]))
            cpu_inp=np.concatenate((cpu_inp,k_cpu.cluster_centers_[k_cpu.predict(cpu_inp)]), axis=1)
            memory_inp=transform_to_target_mem(np.array([np.array(prev_2hr_data)]))
            memory_inp=np.concatenate((memory_inp,k_mem.cluster_centers_[k_mem.predict(memory_inp)]), axis=1)
            last_cpu=cpu_inp[0][-1][0]
            last_mem=memory_inp[0][-1][0]
            pred_val_288 = np.array(bi_attention_mse_cpu(cpu_inp))[0].reshape(-1)
            pred_val_mem=np.array(bi_attention_mse_mem(memory_inp))[0].reshape(-1)
            pred_val_288=remove_nan(pred_val_288,last_cpu)
            pred_val_mem=remove_nan(pred_val_mem,last_mem)
            #print(pred_val_288)

            # last_cpu=transform_to_target_cpu(np.array([np.array(prev_2hr_data)]))[0][-1][0]
            # last_mem=transform_to_target_mem(np.array([np.array(prev_2hr_data)]))[0][-1][0]
            # pred_val_288 = np.array(bi_attention_mse_cpu()[0].reshape(-1)
            # pred_val_mem=np.array(bi_attention_mse_mem(transform_to_target_mem(np.array([np.array(prev_2hr_data)]))))[0].reshape(-1)
            # pred_val_288=remove_nan(pred_val_288,last_cpu)
            # pred_val_mem=remove_nan(pred_val_mem,last_mem)
            # print(pred_val_288)
            # print(pred_val_mem)
            # sys.exit()

            output_288.loc[len(output_288)] = [times[i], a_vm, pred_val_288,pred_val_mem, 1, is_cold, limit]
            count = count + 1
            #print(str(count / len(unique_ids)))
    output_288.to_pickle("/bigtemp/mzw2cu/output/vm_exp/single_soft_rev/" + str(machine) + ".pkl")


for machine in machine_ids:
    print(machine)
    if(os.path.exists("/bigtemp/mzw2cu/output/vm_exp/single_soft_rev/" + str(machine) + ".pkl")):
        continue
    print("Executing for machine " + str(machine))
    df = pd.read_parquet("/p/cloudovercommit/output/clusterdata_a/"+"unpack_vm_samples/"+str(machine)+"-00000-of-00001.parquet")
    print("Executing for machine " + str(machine))
    df["usage"] = df[['max_cpu_usage', 'cpu_limit']].min(axis=1)
    df["max_memory_usage"] = df[['max_memory_usage', 'memory_limit']].min(axis=1)
    df = df.drop(['time',
                  'machine_id', 'alloc_collection_id', 'alloc_instance_index', 'instance_index',
                  'collection_type', 'start_time', 'end_time', 'p10_cpu_usage', 'p20_cpu_usage',
                  'p30_cpu_usage', 'p40_cpu_usage', 'p50_cpu_usage', 'p60_cpu_usage',
                  'p70_cpu_usage', 'p80_cpu_usage', 'p90_cpu_usage', 'p91_cpu_usage',
                  'p92_cpu_usage', 'p93_cpu_usage', 'p94_cpu_usage', 'p95_cpu_usage',
                  'p96_cpu_usage', 'p97_cpu_usage', 'p99_cpu_usage', 'limit'], axis=1)

    df = df.drop(['collection_id', 'random_sample_cpu_usage', 'sample_rate'], axis=1)
    # df=df.drop(['unique_id'],axis=1)
    if ('event_time' in df.columns):
        df = df.drop(['event_time'], axis=1)
    # print(2)

    # df["tasks"]=1

    df["simulated_time"] = df["simulated_time"] / 300000000

    # df["range"]= df["usage"]/df["cpu_limit"]
    df = df[[c for c in df if c not in ['usage']]
            + ['usage']]

    columns = []
    num_features = 0
    uniq_t = sorted(list(df["simulated_time"].unique()))
    df.insert(0, 'week_cos', 0.0)
    df.insert(0, 'week_sin', 0.0)
    df["simulated_time"] = df["simulated_time"].astype(float)
    df["week_cos"] = np.cos(2 * np.pi * (((df['simulated_time']) % (7 * 288)) / (7 * 288)))
    df["week_sin"] = np.sin(2 * np.pi * (((df['simulated_time']) % (7 * 288)) / (7 * 288)))
    # print(4)
    df=df[df["simulated_time"]>uniq_t[int(len(uniq_t)*0.75)]]
    try:
        test_phase(df, machine)
    except Exception as e:
        print(e)



