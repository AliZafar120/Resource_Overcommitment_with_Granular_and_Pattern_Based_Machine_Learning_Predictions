\# Resource Overcommitment with Granular and Pattern Based ML Predictions



This repository implements the data pipeline used to study ML based resource usage peak prediction for overcommitment, based on



Ali Zafar Sadiq, Haiying Shen, Tanmoy Sen, Nan Deng, Sunan Xiang  

“Resource Overcommitment with Granular and Pattern Based Machine Learning Predictions” \[1]



The code processes cluster traces, trains time series models, and runs inference to estimate CPU and memory peaks at task, group, and machine levels.



---



\## Repository layout



\- `requirements.txt`  

&nbsp; Python packages needed for data processing, model training, and inference.



\- `Final\_data\_Processing.py`  

&nbsp; Loads raw trace data, filters machines and tasks, builds time series windows, clusters usage patterns, and prepares training, validation, and test sets.



\- `Final\_data\_Training.py`  

&nbsp; Trains the prediction models on the processed data.  

&nbsp; Examples include LSTM, Bi Directional LSTM with Attention, iTransformer, and pattern augmented variants described in the paper.



\- `Final\_data\_Inference.py`  

&nbsp; Loads trained models and runs inference on test data to predict future CPU and memory usage and their peaks, and to compute savings and violation metrics.



Names and roles of the three scripts match the description in the paper and follow the usual separation of processing, training, and inference used in ML workflows \[1].



---



\## Installation



1\. Install Python 3 and pip on your system.  

&nbsp;  Any recent Python 3 version is fine.



2\. Clone the repository.



3\. Install dependencies from `requirements.txt`.



```bash

pip install -r requirements.txt



