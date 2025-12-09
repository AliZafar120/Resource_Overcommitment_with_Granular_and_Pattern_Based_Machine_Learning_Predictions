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
import tensorflow_addons as tfa
from tensorflow.keras.utils import Sequence
from tensorflow import keras

from tslearn.clustering import TimeSeriesKMeans

# physical_devices = tf.config.list_physical_devices('GPU')
# try:
#   tf.config.experimental.set_memory_growth(physical_devices[0], True)
# except:
#   # Invalid device or cannot modify virtual devices once initialized.
#   print("Mem not ok")
#   pass
os.environ["CUDA_VISIBLE_DEVICES"]="0"
mpl.rcParams['figure.figsize'] = (8, 6)
mpl.rcParams['axes.grid'] = False
sess = tf.compat.v1.Session()
tf.compat.v1.keras.backend.set_session(sess)
clusterdata_tags={1:"a",2:"b",3:"c",4:"d",5:"e",6:"f",7:"g",8:"h"}
clusterdata_cell=clusterdata_tags[int(sys.argv[3])]
file1 = open('/p/cloudovercommit/output/processing_stepwise/sorted_machine_ids/sorted_'+clusterdata_cell+'.txt', 'r')
Lines = sorted(set(map(int, file1.readlines())))
machine_ids = Lines[int(sys.argv[1]):int(sys.argv[2])]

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



def get_num_features():
    global machine_ids
    data_path = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_util_grp_data/"
    return len(pd.read_pickle(data_path+'u_25/inp/'+str(machine_ids[0])+"_u_25.xz")[0].columns)


MAX_EPOCHS=40
Batch_Size=8
OUT_STEPS = 288
input_size = 24
num_features=get_num_features()
print(num_features)
#sys.exit()


clusters=TimeSeriesKMeans().from_pickle("/p/cloudovercommit/output/clusterdata_a/train_combine_util_grp_data/cluster_cpu_mem_6.pkl")


def load_data(data_name,range_start,range_end):
    train_x, train_y=None,None
    data_path = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_combine_util_grp_data/"
    filename=data_name
    # if(data_name.__contains__("u_125") or data_name.__contains__("u_150")):
    #     filename="all"
    
    for machine in machine_ids[range_start:range_end]:
        print("loading: "+str(machine))
        try:
            if(train_x is None):
                train_x=np.array(pd.read_pickle(data_path+data_name+'/inp/'+str(machine)+"_"+filename+".xz"))
                train_y=np.array(pd.read_pickle(data_path+data_name+'/out/'+str(machine)+"_"+data_name+".xz"))

            else:
                train_x=np.vstack((train_x, np.array(pd.read_pickle(data_path+data_name+'/inp/'+str(machine)+"_"+filename+".xz"))))
                train_y = np.vstack((train_y, np.array(pd.read_pickle(data_path+data_name+'/out/'+str(machine)+"_"+data_name+".xz"))))
        except Exception as e:
            
            exc_type, exc_obj, exc_tb = sys.exc_info()
            fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            print(exc_type, fname, exc_tb.tb_lineno)
            #sys.exit()
    print(train_x.shape)
    print(train_y.shape)
    return train_x,train_y

# load_data("u_150",5,6)
# sys.exit()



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


def train_phase(learning_rate, lstm_units, attention_units, pin_tau, save_dir,range_start,range_end):


    def compile_and_fit(model, dataset, savepath):
        try:
            patience=5
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='loss',
                                                              patience=patience,
                                                              mode='min', restore_best_weights=True)
            
            model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
                filepath=savepath,
                monitor='loss',
                mode='min',
                save_best_only=True)
            model.compile(loss=tf.keras.losses.MeanSquaredError(),
                          optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                          metrics=[tf.keras.metrics.MeanAbsolutePercentageError()])

            #model.build()
            x,y=dataset
            train_gen=DataGenerator(x, y, 32)
            history = model.fit(train_gen, epochs=MAX_EPOCHS,
                                callbacks=[early_stopping,model_checkpoint_callback])
            return history.history["loss"]
        except Exception as e:
            exc_type, exc_obj, exc_tb = sys.exc_info()
            fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            print(exc_type, fname, exc_tb.tb_lineno)

    print("features")
    print(num_features)
    # unique_id and simulated_time remove
    # print(selected_series_in_array[0])
    bi_attention_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(OUT_STEPS * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([OUT_STEPS, num_features])
    ])

    if not os.path.exists(save_dir + '/'):
        os.makedirs(save_dir + '/')
    if not os.path.exists(save_dir + '/util'):
        os.makedirs(save_dir + '/util')

    if(os.path.exists(save_dir + '/util/25_util_combine_rmse_all.index')):
        bi_attention_model.load_weights(save_dir + '/util/25_util_combine_rmse_all')
    else:
        bi_attention_model.build() 
    history=compile_and_fit(bi_attention_model,load_data("u_25",range_start,range_end),save_dir + '/util/25_util_combine_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/util'+'/25_util_combine_rmse_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/util'+'/25_util_combine_rmse_all')

    bi_attention_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(OUT_STEPS * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([OUT_STEPS, num_features])
    ])
    if(os.path.exists(save_dir + '/util/50_util_combine_rmse_all.index')):
        bi_attention_model.load_weights(save_dir + '/util/50_util_combine_rmse_all')
    else:
        bi_attention_model.build()
    
    history=compile_and_fit(bi_attention_model,load_data("u_50",range_start,range_end),save_dir + '/util/50_util_combine_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/util'+'/50_util_combine_rmse_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/util'+'/50_util_combine_rmse_all')

    bi_attention_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(OUT_STEPS * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([OUT_STEPS, num_features])
    ])



    if(os.path.exists(save_dir + '/util/75_util_combine_rmse_all.index')):
        bi_attention_model.load_weights(save_dir + '/util/75_util_combine_rmse_all')
    else:
        bi_attention_model.build()

    history=compile_and_fit(bi_attention_model,load_data("u_75",range_start,range_end),save_dir + '/util/75_util_combine_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/util'+'/75_util_combine_rmse_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/util'+'/75_util_combine_rmse_all')

    bi_attention_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(OUT_STEPS * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([OUT_STEPS, num_features])
    ])


    if(os.path.exists(save_dir + '/util/100_util_combine_rmse_all.index')):
        bi_attention_model.load_weights(save_dir + '/util/100_util_combine_rmse_all')
    else:
        bi_attention_model.build()

    history=compile_and_fit(bi_attention_model,load_data("u_100",range_start,range_end),save_dir + '/util/100_util_combine_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/util'+'/100_util_combine_rmse_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/util'+'/100_util_combine_rmse_all')


    bi_attention_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(OUT_STEPS * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([OUT_STEPS, num_features])
    ])
    #bi_attention_model=bi_attention_model.load_weights

    if(os.path.exists(save_dir + '/util/125_util_combine_rmse_all.index')):
        bi_attention_model.load_weights(save_dir + '/util/125_util_combine_rmse_all')
    else:
        bi_attention_model.build()

    history=compile_and_fit(bi_attention_model,load_data("u_125",range_start,range_end),save_dir + '/util/125_util_combine_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/util'+'/125_util_combine_rmse_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/util'+'/125_util_combine_rmse_all')

    bi_attention_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size, num_features,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True)),
        Attention(attention_units),
        tf.keras.layers.Dense(OUT_STEPS * num_features,
                              kernel_initializer=tf.initializers.zeros()),
        tf.keras.layers.Reshape([OUT_STEPS, num_features])
    ])
    #bi_attention_model=bi_attention_model.load_weights

    if(os.path.exists(save_dir + '/util/150_util_combine_rmse_all.index')):
        bi_attention_model.load_weights(save_dir + '/util/150_util_combine_rmse_all')
    else:
        bi_attention_model.build()

    history=compile_and_fit(bi_attention_model,load_data("u_150",range_start,range_end),save_dir + '/util/150_util_combine_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/util'+'/150_util_combine_rmse_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/util'+'/150_util_combine_rmse_all')






start=[i*50 for i in range(0,80)]
end= [i*50 for i in range(1,80+1)]

if(len(start)!=len(end)):
    print("Please redefine ranges")
    sys.exit()

for i in range(len(start)):
    model_name = "attention_pin"

    save_dir = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_model"
    if(os.path.exists(save_dir +  '/util'+'/all_util_combine_rmse_'+str(start[i])+"_"+str(end[i])+".index")):
        continue
    #print(start[i])
    learning_rate = 0.001
    pin_tau = 0.9
    lstm_units = 32
    attention_units = 32
    train_phase(learning_rate, lstm_units, attention_units, pin_tau, save_dir,start[i],end[i])

# model_name = "attention_pin"
# save_dir = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_model"
# learning_rate = 0.001
# pin_tau = 0.9
# lstm_units = 32
# attention_units = 32
# train_phase(learning_rate, lstm_units, attention_units, pin_tau, save_dir)
