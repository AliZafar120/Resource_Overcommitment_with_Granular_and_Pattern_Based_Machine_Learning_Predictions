import glob
import os
import datetime
import json
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import mean_absolute_percentage_error,mean_squared_error

from tensorflow import keras
import numpy as np

from keras import layers
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Multi-head self-attention layer
    attention = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    attention = layers.LayerNormalization(epsilon=1e-6)(attention + inputs)
    
    # Feed-forward layer
    ff = layers.Dense(ff_dim, activation="tanh")(attention)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(inputs.shape[-1])(ff)
    
    return layers.LayerNormalization(epsilon=1e-6)(ff + attention)

# Transformer-based model that captures both long-term and within-feature dependencies
def transformer_model(input_size, num_features, lstm_units, attention_units, num_heads=2, ff_dim=64, num_layers=4, out_steps=288):
    inputs = layers.Input(shape=(input_size, num_features))
    
    # Initial Bidirectional LSTM to capture sequential dependencies
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True))(inputs)
    
    # Stacking Transformer Encoders to capture long-term and feature dependencies
    for _ in range(num_layers):
        x = transformer_encoder(x, head_size=lstm_units, num_heads=num_heads, ff_dim=ff_dim)
    
    # Apply attention mechanism over the sequences
    attention = Attention(attention_units)(x)  # Replace this with a suitable attention layer you are using
    
    # Output layer to predict future steps
    outputs = layers.Dense(out_steps * num_features, kernel_initializer=tf.initializers.zeros())(attention)
    outputs = layers.Reshape([out_steps, num_features])(outputs)
    
    return tf.keras.Model(inputs=inputs, outputs=outputs)

import os
from tensorflow.keras.utils import Sequence
os.environ["CUDA_VISIBLE_DEVICES"]="0"
class DataGenerator(Sequence):
    def __init__(self, x_set, y_set, batch_size):
        self.x, self.y = x_set, y_set
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.x) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_x = self.x[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_y = self.y[idx * self.batch_size:(idx + 1) * self.batch_size]
        return batch_x, batch_y


mpl.rcParams['figure.figsize'] = (8, 6)
mpl.rcParams['axes.grid'] = False
#from keras import backend as K

sess = tf.compat.v1.Session()
tf.compat.v1.keras.backend.set_session(sess)
os.environ["CUDA_VISIBLE_DEVICES"]="0"

def write_to_file(dict_list, file_path):
    with open(file_path, 'a') as f:
        for item in dict_list:
            for key, value in item.items():
                f.write(key +" "+str(value) +'\n')
            f.write("\n\n")
        f.close()
def get_num_features():
    return 17
#print(get_num_features())

#sys.exit()

#max_min=pd.read_pickle('/p/cloudovercommit/output/clusterdata_a/train_vmlv_data/max_min.pkl')
# for x in max_min["min"].keys():
#     if(x in ['simulated_time', 'unique_id','simulated_machine']):
#         continue
#     if(math.isnan(max_min["min"][x])):
#         max_min["min"][x] = 0
#     elif(max_min["min"][x]<0):
#         max_min["min"][x]=0

MAX_EPOCHS=40
Batch_Size=8
OUT_STEPS = 288
input_size = 24
num_features=get_num_features()

class Attention(tf.keras.layers.Layer):
    def __init__(self, units):
        super(Attention, self).__init__()
        self.W = tf.keras.layers.Dense(units, activation='tanh')
        self.V = tf.keras.layers.Dense(1)

    def call(self, inputs):
        # Compute attention scores
        score = tf.nn.tanh(self.W(inputs))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)

        # Apply attention weights to input
        context_vector = attention_weights * inputs
        context_vector = tf.reduce_sum(context_vector, axis=1)

        return context_vector


# !pip install tensorflow_addons

import tensorflow_addons as tfa


# def parse_and_preprocess(file_path):
#     print(file_path)
#     x = pd.read_parquet(file_path)
#     x = x.drop(['simulated_time',"simulated_machine", 'unique_id','sample_rate','limit',"p50_cpu_usage","event_time"], axis=1)
#     for i in range(25-int(len(x)/2)):
#         x.loc[-1] = [0 for i in range(len(x.columns))]
#         x.index = x.index + 1
#         x = x.sort_index()
#     for i in range(288+24-len(x)):
#         x.loc[len(x)] = [0 for i in range(len(x.columns))]
#     x=x[['week_sin', 'week_cos', 'day_sin', 'day_cos', 'priority',
#        'scheduling_class', 'page_cache_memory', 'cycles_per_instruction',
#        'memory_accesses_per_instruction', 'avg_cpu_usage', 'avg_memory_usage',
#        'max_cpu_usage', 'max_memory_usage', 'assigned_memory', 'p0_cpu_usage',
#        'p98_cpu_usage', 'memory_limit', 'cpu_limit', 'usage']]
#     for column_name in x.columns:
#         if (column_name == "collection_id"):
#             x[column_name] = x[column_name].apply(
#                 lambda x: (x - max_min["min"][column_name]) / (sys.maxsize - max_min["min"][column_name]))
#             continue
#         x[column_name] = x[column_name].apply(
#             lambda x: (x - max_min["min"][column_name]) / (max_min["max"][column_name] - max_min["min"][column_name]))
    

#     x=x.fillna(0)
#     x=x.replace(np.nan, 0)
#     x = x.replace(float('-inf'), 0)
#     label_width = OUT_STEPS
#     total_window_size = input_size + OUT_STEPS
#     input_slice = slice(0, input_size)
#     label_start = total_window_size - OUT_STEPS
#     labels_slice = slice(label_start, None)

#     def make_dataset_from_data(data, total_window_size):
#         data = np.array(data, dtype=np.float32)
#         ds = tf.keras.utils.timeseries_dataset_from_array(
#             data=data,
#             targets=None,
#             sequence_length=total_window_size,
#             sequence_stride=1,
#             shuffle=True,
#             batch_size=Batch_Size, )
#         return ds

#     def split_window_for_data(features):
#         inputs = features[:, input_slice, :]
#         labels = features[:, labels_slice, :]
#         inputs.set_shape([None, input_size, None])
#         labels.set_shape([None, label_width, None])
#         return inputs, labels

#     return make_dataset_from_data(x, input_size + OUT_STEPS).map(split_window_for_data)

clusterdata_tags={1:"a",2:"b",3:"c",4:"d",5:"e",6:"f",7:"g",8:"h"}
clusterdata_cell=clusterdata_tags[int(sys.argv[3])]
file1 = open('/p/cloudovercommit/output/processing_stepwise/sorted_machine_ids/sorted_'+clusterdata_cell+'.txt', 'r')
Lines = sorted(set(map(int, file1.readlines())))
machine_ids = Lines[int(sys.argv[1]):int(sys.argv[2])]
not_exist=[]
print(1)
#/p/cloudovercommit/code/prediction/Train_Test/VM_Level/onestep/newtraindata
def datagenerator(folder_path,range_start,range_end):
    train_x, train_y=None,None
    for machine in machine_ids[range_start:range_end]:
        print("loading file for machine id "+str(machine))
        try:
            if(train_x is None):
                train_x=np.load(folder_path+os.path.sep+"vm_trainx"+os.path.sep+str(machine)+".npz")["arr"]
                train_y = np.load(folder_path+os.path.sep+"vm_trainy"+os.path.sep+str(machine)+".npz")["arr"]
            else:
                train_x=np.vstack((train_x,np.load(folder_path+os.path.sep+"vm_trainx"+os.path.sep+str(machine)+".npz")["arr"]))
                train_y=np.vstack((train_y,np.load(folder_path+os.path.sep+"vm_trainy"+os.path.sep+str(machine)+".npz")["arr"]))
        except:
            continue
    return (train_x, train_y)
class LossToFileCallback(keras.callbacks.Callback):

    def __init__(self, filepath):
        super(LossToFileCallback, self).__init__()
        self.filepath = filepath

    def on_epoch_end(self, epoch, logs=None):
        with open(self.filepath, 'a') as f:
            f.write(str(epoch) + ',' + str(logs['loss']) + '\n')

class LossToFileCallback(keras.callbacks.Callback):

    def __init__(self, filepath):
        super(LossToFileCallback, self).__init__()
        self.filepath = filepath

    def on_epoch_end(self, epoch, logs=None):
        with open(self.filepath, 'a') as f:
            f.write(str(epoch) + ',' + str(logs['loss']) + '\n')

def train_phase(learning_rate, lstm_units, attention_units, pin_tau, save_dir,range_start, range_end):
    if not os.path.exists(save_dir + '/'):
        os.makedirs(save_dir + '/')
    if not os.path.exists(save_dir + '/vm'):
        os.makedirs(save_dir + '/vm')

    def compile_and_fit(model, patience=5):
        x,y=datagenerator("/bigtemp/mzw2cu/output/vm_dataset/vm_data",range_start, range_end)
        train_gen=DataGenerator(x,y,32)
        history=None
        if(os.path.exists(save_dir + '/vm/test_datagen_all.index')):
            model.load_weights(save_dir + '/vm/test_datagen_all')
        try:
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='loss',
                                                              patience=patience,
                                                              mode='min', restore_best_weights=True)
            from keras.callbacks import CSVLogger
            csv_logger = CSVLogger('./log.csv', append=True, separator=';')
            model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
                    filepath=save_dir + '/train_model'+'/temp',
                    save_weights_only=True,
                    monitor='loss',
                    mode='min',
                    save_best_only=True)

            model.compile(loss=tf.keras.losses.MeanSquaredError(),
                          optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                          metrics=[tf.keras.metrics.MeanAbsolutePercentageError()])

            history = model.fit(train_gen, epochs=MAX_EPOCHS,
                                callbacks=[early_stopping,model_checkpoint_callback,LossToFileCallback(save_dir +'/loss.csv')])
        except Exception as e:
            print(e)
            sys.exit()
        return history

    print("features")
    print(num_features)
    # unique_id and simulated_time remove
    # print(selected_series_in_array[0])
    bi_attention_mse_model = transformer_model(input_size, num_features, lstm_units, attention_units, num_heads=4, ff_dim=128, num_layers=6, out_steps=OUT_STEPS)



    #datagen = datagenerator(data_path)
    mse = compile_and_fit(bi_attention_mse_model)
    bi_attention_mse_model.save_weights(save_dir + '/vm/bi_at_test_datagen_'+str(range_start)+"_"+str(range_end))
    bi_attention_mse_model.save_weights(save_dir + '/vm/test_datagen_all')
    return bi_attention_mse_model

# start=[i*700 for i in range(0,int(len(machine_ids)/700))]
# end= [i*700 for i in range(1,int(3501/700)+1)]

start=[i*20 for i in range(0,100)]
end= [i*20 for i in range(1,
                          100+1)]

print(2)
if(len(start)!=len(end)):
    print("Please redefine ranges")
    sys.exit()
print(3)
for i in range(len(start)):
    model_name = "attention_pin"

    save_dir = "/bigtemp/mzw2cu/output/vm_dataset"
    print(start[i])
    if (os.path.exists(save_dir +  '/vm/bi_at_test_datagen_'+str(start[i])+"_"+str(end[i])+'.index')):
        print("continue")
        continue
        #model.load_weights(save_dir + '/vm/bi_at_mse_all288_datagen_all')
    learning_rate = 0.001
    pin_tau = 0.9
    lstm_units = 32
    attention_units = 32
    train_phase(learning_rate, lstm_units, attention_units, pin_tau, save_dir,start[i],end[i])

    


