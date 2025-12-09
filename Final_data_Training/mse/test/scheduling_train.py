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
import tensorflow_addons as tfa
from tensorflow.keras.utils import Sequence
from tensorflow import keras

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


os.environ["CUDA_VISIBLE_DEVICES"]="0"
mpl.rcParams['figure.figsize'] = (8, 6)
mpl.rcParams['axes.grid'] = False
import glob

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
    #data_path = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_sched_grp_data/"
    #columns=np.array(pickle.load(lzma.open(glob.glob(data_path+'s_0/inp/20736635*')[0])))
    #print(columns.shape)
    return 18
print(get_num_features())
##sys.exit()

MAX_EPOCHS=40
Batch_Size=8
OUT_STEPS = 288
input_size = 24
num_features=get_num_features()
print(num_features)


def load_data(data_name,range_start,range_end):
    train_x, train_y=None,None
    data_path = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_sched_grp_data/"
    machine_count=0
    print(range_start)
    for machine in machine_ids[range_start:range_end]:
        machine_count=machine_count+1
        print("Loading machine number "+str(machine_count))
        try:
            if(train_x is None):
                train_x=np.array(pd.read_pickle(data_path+data_name+'/inp/'+str(machine)+"_"+data_name+".xz"))
                train_y=np.array(pd.read_pickle(data_path+data_name+'/out/'+str(machine)+"_"+data_name+".xz"))
                # train_y=np.array(pd.read_pickle(data_path+data_name+'/out/'+str(machine)+"_"+data_name+".xz"))[:,:,:-1]

            else:
                train_x=np.vstack((train_x, np.array(pd.read_pickle(data_path+data_name+'/inp/'+str(machine)+"_"+data_name+".xz"))))
                train_y = np.vstack((train_y, np.array(pd.read_pickle(data_path+data_name+'/out/'+str(machine)+"_"+data_name+".xz"))))
        except:
            continue
    return train_x,train_y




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


def train_phase( learning_rate, lstm_units, attention_units, pin_tau, save_dir,range_start,range_end):


    def compile_and_fit(model, dataset, savepath):
        patience=5
        try:
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='loss',
                                                              patience=patience,
                                                              mode='min', restore_best_weights=True)
            model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
                filepath=savepath,
                monitor='loss',
                mode='min', save_best_only=True)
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
            print(e)
            print(exc_type, fname, exc_tb.tb_lineno)
            sys.exit()

    print("features")
    print(num_features)
    # unique_id and simulated_time remove
    # print(selected_series_in_array[0])
    bi_attention_model = transformer_model(input_size, num_features, lstm_units, attention_units, num_heads=4, ff_dim=128, num_layers=6, out_steps=OUT_STEPS)

    if not os.path.exists(save_dir + '/'):
        os.makedirs(save_dir + '/')
    if not os.path.exists(save_dir + '/scheduling'):
        os.makedirs(save_dir + '/scheduling')

    if(os.path.exists(save_dir + '/scheduling/s_0_or_tanh_rmse_norm_all.index')):
        bi_attention_model.load_weights(save_dir + '/scheduling/s_0_or_tanh_rmse_norm_all')
    

    history=compile_and_fit(bi_attention_model,load_data("s_0",range_start,range_end),save_dir + '/scheduling/s_0_or_tanh_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/scheduling/s_0_or_tanh_rmse_norm_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/scheduling/s_0_or_tanh_rmse_norm_all')


    bi_attention_model = transformer_model(input_size, num_features, lstm_units, attention_units, num_heads=4, ff_dim=128, num_layers=6, out_steps=OUT_STEPS)


    if(os.path.exists(save_dir + '/scheduling/s_1_or_tanh_rmse_norm_all.index')):
        bi_attention_model.load_weights(save_dir + '/scheduling/s_1_or_tanh_rmse_norm_all')
    

    history=compile_and_fit(bi_attention_model,load_data("s_1",range_start,range_end),save_dir + '/scheduling/s_1_or_tanh_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/scheduling/s_1_or_tanh_rmse_norm_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/scheduling/s_1_or_tanh_rmse_norm_all')


    bi_attention_model = transformer_model(input_size, num_features, lstm_units, attention_units, num_heads=4, ff_dim=128, num_layers=6, out_steps=OUT_STEPS)

    if(os.path.exists(save_dir + '/scheduling/s_2_or_tanh_rmse_norm_all.index')):
        bi_attention_model.load_weights(save_dir + '/scheduling/s_2_or_tanh_rmse_norm_all')
    

    history=compile_and_fit(bi_attention_model,load_data("s_2",range_start,range_end),save_dir + '/scheduling/s_2_or_tanh_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/scheduling/s_2_or_tanh_rmse_norm_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/scheduling/s_2_or_tanh_rmse_norm_all')


    bi_attention_model = transformer_model(input_size, num_features, lstm_units, attention_units, num_heads=4, ff_dim=128, num_layers=6, out_steps=OUT_STEPS)

    if(os.path.exists(save_dir + '/scheduling/s_3_or_tanh_rmse_norm_all.index')):
        bi_attention_model.load_weights(save_dir + '/scheduling/s_3_or_tanh_rmse_norm_all')
    

    history=compile_and_fit(bi_attention_model,load_data("s_3",range_start,range_end),save_dir + '/scheduling/s_3_or_tanh_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/scheduling/s_3_or_tanh_rmse_norm_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/scheduling/s_3_or_tanh_rmse_norm_all')

    bi_attention_model = transformer_model(input_size, num_features, lstm_units, attention_units, num_heads=4, ff_dim=128, num_layers=6, out_steps=OUT_STEPS)

    if(os.path.exists(save_dir + '/scheduling/sall_or_tanh_rmse_norm_all.index')):
        bi_attention_model.load_weights(save_dir + '/scheduling/sall_or_tanh_rmse_norm_all')
    

    history=compile_and_fit(bi_attention_model,load_data("sall",range_start,range_end),save_dir + '/scheduling/sall_or_tanh_rmse_temp')
    print(history)
    bi_attention_model.save_weights(save_dir + '/scheduling/sall_or_tanh_rmse_norm_'+str(range_start)+"_"+str(range_end))
    bi_attention_model.save_weights(save_dir + '/scheduling/sall_or_tanh_rmse_norm_all')




start=[i*50 for i in range(0,80)]
end= [i*50 for i in range(1,80+1)]

if(len(start)!=len(end)):
    print("Please redefine ranges")
    sys.exit()


for i in range(len(start)):
    model_name = "attention_pin"

    save_dir = "/p/cloudovercommit/output/clusterdata_"+clusterdata_cell+"/train_model"
    if(os.path.exists(save_dir + '/scheduling/sall_or_tanh_rmse_norm_'+str(start[i])+"_"+str(end[i])+".index")):
        continue
    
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

