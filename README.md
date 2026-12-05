## Master_Thesis_Project
# Dynamic Smart Office Environment for Occupancy Detection Utilizing a Neural Network

Developed a privacy-preserving smart office occupancy detection system addressing space optimization and safety challenges in modern workplaces. Built an integrated IoT solution using a Red Pitaya controller with ultrasonic sensors, YOLO object detection, and LSTM neural networks for time-series analysis. Achieved 98.17% accuracy through rigorous model comparison (LSTM vs GRU vs BiLSTM). The system enables real-time occupancy monitoring while preserving privacy, supporting efficient space management and automated building controls for smart office environments.

### 1. Introduction and Initial Idea
In today's modern workplaces, optimizing space utilization, ensuring privacy, and improving safety are crucial challenges. The increasing demand for smart office environments has driven the need for advanced technologies that can efficiently and accurately determine whether a space is occupied or unoccupied. My thesis project set out to address these challenges by developing a dynamic occupancy detection system using a Long Short-Term Memory (LSTM) neural network model. The primary objective was to create a system that is both reliable and privacy-preserving, while also specifically leveraging the ultrasonic sensor integrated with the Red Pitaya device. This integration was crucial because the ultimate goal was to ensure that in the future this LSTM model could be seamlessly incorporated into the Red Pitaya software system, enabling the Red Pitaya device to be deployed in smart office spaces for real-time occupancy detection.

#### *Initial Considerations:*
When conceptualizing this project, it became clear that traditional occupancy detection systems, often relying on simple motion sensors or cameras, have significant limitations. These systems frequently struggle with issues like false positives or negatives, and camera-based solutions raise concerns about surveillance and data privacy. Recognizing these challenges, I explored more sophisticated approaches that could offer better accuracy and privacy protection while remaining compatible with the Red Pitaya platform.


#### *Choice of Technology:*
Given the sequential nature of the data, where sensor readings need to be analyzed over time, a Recurrent Neural Network (RNN) was identified as a natural fit for this work. However, RNNs are known to suffer from issues like vanishing and exploding gradients, particularly with long sequences. To overcome these challenges, through research and experimentation, a Long Short-Term Memory (LSTM) network, an advanced variant of RNNs, was chosen. LSTMs effectively capture long-term dependencies in time-series data, making them well-suited for analyzing temporal patterns in occupancy data.


### 2. Research Work
The core of this research focused on creating a reliable and privacy-preserving occupancy detection system for smart office environments. The key research question guiding this work was: **How to design a reliable and privacy-preserving occupancy detection system for a dynamic smart office environment, using an ultrasonic sensor integrated with a Red Pitaya controller device?**

### 3. Scope of Research
To address this question, the research focused on using labeled sensor data from an ultrasonic sensor integrated with the Red Pitaya controller device alongside deep learning techniques. The goal was to evaluate sequence models capable of adapting to dynamic workplace conditions while preserving occupant privacy, and to prepare the trained model for future integration into the Red Pitaya system. (Note: In practice, moving from data collected with a combined Red Pitaya and camera setup to standalone ultrasonic-only inference introduces differences in FFT signal characteristics that must be accounted for during deployment.)

![Proposed Model System Design](https://github.com/user-attachments/assets/438402f9-878f-4dc4-857a-6421ef02c54e)

### 4. Research Methodology
#### *Physical Environment Setup:*

The physical setup involved placing the Red Pitaya equipped with an ultrasonic sensor in a simulated office space to collect time-series data on occupant activity. To generate ground-truth labels during data collection, an "Auxiliary System", comprising the integrated ultrasonic sensor and Red Pitaya device paired with a webcam-based YOLO object detection pipeline (built in coordination with a combined Red Pitaya and camera setup), was used to label samples as occupied or non-occupied. This labeled dataset was then used to train sequence models to detect occupancy patterns.
![image](https://github.com/user-attachments/assets/0f2cf96e-7c9e-4866-b3d7-18fdd2547353)

    Fig: Occupant Detection Environment Setup

![image](https://github.com/user-attachments/assets/d73e49d6-06ae-4db6-8302-b97ba5a56a86)

    Fig: Non-Occupant Detection Environment Setup

#### *Data Collection & Label Extraction:*

*Data Acquisition:*
Data collection was a key phase of the project, using the auxiliary setup (ultrasonic sensor with Red Pitaya controller and webcam-based YOLO object detection for labeling) to gather over 130,000 labeled samples categorized into occupied and non-occupied states. The processed readings were stored in Fast Fourier Transform (FFT) representation, paired with labels, and consolidated into a CSV dataset for model training.

*Data Processing:*
Ultrasonic sensor signals were transformed into Fast Fourier Transform (FFT) features to capture frequency-domain characteristics relevant to occupancy changes. Labels derived from the YOLO object detection output/image folders were mapped and merged with the FFT features into a structured CSV dataset (`FFT_Labeled_Data_70K.csv`, containing 136,425 rows and 85 features in the training notebook) used to train and evaluate the neural network models.

Here's a snippet of the code used for data processing:
```python
# Function to extract labels from ultrasonic data filenames
def extract_label_ultrasonic(filename):
    # map "p" as Occupied/Person
    label_map = {"p": "1", "o": "0", "c": "0"}  # mapping both "o" and "c" as Unoccupied
    label_key = os.path.splitext(os.path.basename(filename))[0].split("_")[2].lower()
    return label_map.get(label_key, "unknown")

# Convert ultrasonic data from .npy files to CSV format and merge each sample with labels
def convert_ultrasonic_to_csv(ultrasonic_sensor_folder, output_csv):
    dataframes = []
    for root, dirs, files in os.walk(ultrasonic_sensor_folder):
        for file in files:
            if file.endswith(".npy"):
                filepath = os.path.join(root, file)
                data = np.load(filepath)
                ultrasonic_data = [i[0] for i in struct.iter_unpack('@h', data.tobytes()[64:])]
                tmp_df = pd.DataFrame([ultrasonic_data])
                tmp_df.insert(0, "label", [extract_label_ultrasonic(file)])
                dataframes.append(tmp_df)
    final_dataframe = pd.concat(dataframes, ignore_index=True)
    final_dataframe.to_csv(output_csv, index=False)
```

*Data Loading:*

```python
# Loading the input filepath
fft_data = pd.read_csv(r'C:\Users\yousuf\source\repos\IndividualProject_Mr.PechThesisDataset&Model\ThesisModel\Thesis_Datasets(WithLabels)\ultrasonic_sensor_data\FFT_Labeled_Data_70K.csv')
```

#### *Data Preprocessing and Feature Extraction:*
```python
# Extracting features (excluding the first column which has the labels)
X_fft = fft_data.iloc[:, 1:].values

# Extracting labels (using the first column as the labels)
y_fft = fft_data.iloc[:, 0].values.astype(int)
```
#### Display the shapes of features and labels to verify the extraction
```python
print("\nShape of features (X_fft):", X_fft.shape)
print("Shape of labels (y_fft):", y_fft.shape)
fft_data.shape
```
```
Shape of features (X_fft): (136425, 85)
Shape of labels (y_fft): (136425,)
```
```
# Splitting training & testing set parameters (70% train / 30% test)
X_fft_train, X_fft_test, y_fft_train, y_fft_test = train_test_split(X_fft, y_fft, test_size=0.3, random_state=42)
```

*Result:*
```
Shapes of input data:
 X_fft_train shape: (95497, 85)
 X_fft_test shape: (40928, 85)

 Shapes of labels:
 y_fft_train shape: (95497,)
 y_fft_test shape: (40928,)

 Distribution of labels in the training set:
 1    51491
 0    44006
 Name: count, dtype: int64

 Distribution of labels in the testing set:
 1    21908
 0    19020
 Name: count, dtype: int64
```

### 5. Developing a Deep Learning Model (RNN-LSTM)
#### Model Development: 
Developed sequence models using LSTM networks in TensorFlow/Keras to process FFT feature sequences and model temporal occupancy patterns.Model Integration: Saved the trained model and weights so they can be evaluated and considered for future integration into Red Pitaya's software workflow.

#### Ensuring Privacy:
Privacy Focus: Trained the classification model on FFT features derived from ultrasonic sensor signals rather than relying on camera feeds at inference time, while using camera/YOLO labeling only during dataset creation.

### 6. Why LSTM for Occupancy Detection?

Fig: LSTM Neural Network Layout 
[[Source]](https://medium.com/@pradnyakokil24/fruit-and-vegetable-identification-system-using-efficient-convolutional-neural-networks-for-146f1fe7c139)

#### Sequential Data Handling:
LSTM networks are designed to process sequential inputs, making them well-suited for analyzing ordered feature sequences across sensor observations.

#### Handling Long-Term Dependencies:
LSTMs use gating mechanisms (input, forget, and output gates) that help regulate information flow across steps and mitigate vanishing gradients in standard RNNs, supporting occupancy classification over sequential observations.

### 7. Implementation and Experiments

#### Model Implementation:
The LSTM model was implemented in Python using Keras with TensorFlow as the backend. Dropout layers were added after each LSTM layer to help reduce overfitting. The best-performing 3-layer LSTM architecture (83,009 trainable parameters) consists of:

- __First LSTM Layer__: 64 units (```return_sequences=True```) taking input shape ```(85, 1)```

- __Second LSTM Layer__: 64 units (```return_sequences=True```)

- __Third LSTM Layer__: 64 units (```return_sequences=False```)

- __Dropout Layers__: Dropout with a rate of ```0.5``` after each LSTM layer

- __Output (Dense) Layer__: 1 unit with ```sigmoid``` activation for binary classification (occupied vs. non-occupied)

#### Training & Validation Setup:
Model training and evaluation in the notebook use a 70/30 train/test split (```train_test_split``` with ```test_size=0.3, random_state=42```) along with ```validation_data``` during ```model.fit()``` and callback-based monitoring:

- __Optimizer & Learning Rate__: Adam with ```learning_rate=0.001``` and ```binary_crossentropy``` loss

- __Batch Size__: ```32```

- __Max Epochs & Callbacks__: Up to ```50``` epochs with ```EarlyStopping``` and ```ModelCheckpoint``` to retain the best weights.

Here's the core model training setup from the notebook:

```
Python

# Building LSTM layers
rnn_lstm_model = Sequential()

# 1st LSTM layer with 64 units
rnn_lstm_model.add(LSTM(64, input_shape=(X_fft_train.shape[1], 1), return_sequences=True))
rnn_lstm_model.add(Dropout(0.5))

# 2nd LSTM layer with 64 units
rnn_lstm_model.add(LSTM(64, return_sequences=True))
rnn_lstm_model.add(Dropout(0.5))

# 3rd LSTM layer with 64 units
rnn_lstm_model.add(LSTM(64))
rnn_lstm_model.add(Dropout(0.5))

# Output layer with Sigmoid activation for binary classification
rnn_lstm_model.add(Dense(1, activation='sigmoid'))

# Model compilation with Adam optimizer
rnn_lstm_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Model training
history = rnn_lstm_model.fit(
    X_fft_train.reshape(X_fft_train.shape[0], X_fft_train.shape[1], 1),
    y_fft_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_fft_test.reshape(X_fft_test.shape[0], X_fft_test.shape[1], 1), y_fft_test),
    callbacks=[early_stopping, checkpoint]
)
```

The full notebook is available here: [See Here](https://github.com/aishincp/Master_Thesis_Project/blob/main/Code/Thesis_OccupancyDetection_LSTM_Model.ipynb)


#### Model Selection Experiments:
Experiments were conducted to compare recurrent architectures and layer configurations on the dataset.

##### Experiment 1: Initial Model Selection [LSTM vs. GRU vs. BiLSTM]:
LSTM, GRU, and BiLSTM architectures were evaluated under a consistent configuration for comparison:

- Number of Layers: 3 layers
- Units per Layer: 64 units
- Learning Rate: ```0.001```
- Dropout Rate: ```0.5```

| NN Model | Accuracy | ROC AUC | Loss | Precision | Recall | F1 Score |
| --- | --- | --- | --- | --- | --- | --- |
| LSTM | 0.9817 | 0.9814 | 0.0630 | 0.9802 | 0.9858 | 0.9830 |
| GRU | 0.9726 | 0.9721 | 0.0872 | 0.9701 | 0.9790 | 0.9745 |
| BiLSTM | 0.9768 | 0.9764 | 0.0765 | 0.9758 | 0.9810 | 0.9784 |

__Observation__: Across these comparison runs, the __3-layer LSTM__ achieved higher accuracy, ROC AUC, precision, recall, and F1 score than GRU and BiLSTM.

##### Experiment 2: Layer Configuration Optimization:
Four LSTM depth/unit configurations were compared:

- Configuration A: 4 LSTM layers (```128, 64, 64, 64```) + Dense output (```1```)
- Configuration B: 4 LSTM layers (```64, 64, 64, 64```) + Dense output (```1```)
- Configuration C: 3 LSTM layers (```64, 64, 64```) + Dense output (```1```)
- Configuration D: 2 LSTM layers (```64, 64```) + Dense output (```1```)
  
| Configurations | Layers | Accuracy | ROC AUC | Precision | Recall | F1 Score |
| --- | --- | --- | --- | --- | --- | --- |
| A | 128, 64, 64, 64, 1 | 0.9765 | 0.9762 | 0.9762 | 0.9799 | 0.9781 |
| B | 64, 64, 64, 64, 1 | 0.9735 | 0.9730 | 0.9705 | 0.9803 | 0.9754 |
| C | 64, 64, 64, 1 | 0.9817 | 0.9814 | 0.9802 | 0.9858 | 0.9830 |
| D | 64, 64, 1 | 0.9800 | 0.9797 | 0.9795 | 0.9769 | 0.9767 |

__Observation__: __Configuration C__ (three 64-unit LSTM layers) achieved the strongest results among the tested configurations, while deeper 4-layer variants did not improve performance. (In the notebook's test-set evaluation run, the model records ```0.9810``` test accuracy, ```0.0653``` test loss, ```0.9804``` test ROC AUC, and ```0.9713``` test average precision.)

__Summary__: Across the tested recurrent models and layer depths, the __3-layer LSTM (```64, 64, 64```)__ trained with ```Adam``` (```learning_rate=0.001```), batch size ```32```, Dropout(```0.5```), and early stopping/checkpointing delivered the strongest classification performance on the evaluation split.


### 8. Model Evaluation

__1. Confusion Matrix for Training & Testing Data:__

![image](https://github.com/user-attachments/assets/48385d97-72a6-4e3e-8db4-8d8b7fa60a7c)

     Fig: Confusion Matrix of Training Data

![image](https://github.com/user-attachments/assets/fa7ba14e-1a44-4c1a-b458-2c9b50556db8)

     Fig: Confusion Matrix of Testing Data

__2. Performance Metrics for Training & Testing Data:__

![image](https://github.com/user-attachments/assets/844932d0-9801-49a0-b205-5331a554893e)

     Fig: Training accuracy 

![image](https://github.com/user-attachments/assets/8e749a2d-0f93-4dc5-8757-dbb15dcc4f0f)

     Fig: Training loss 

__3. Saving the Model:__
The trained model weights and Keras model artifact are saved for reuse and future integration workflows.
```
Python
# Load the model weights
rnn_lstm_model.load_weights('best_rnn_lstm_model.weights.h5')

# Save the model with weights in Keras TensorFlow format
tf.keras.models.save_model(rnn_lstm_model, 'rnn_lstm_model.keras')
```

Saved Model [See Here](https://github.com/aishincp/Master_Thesis_Project/tree/main/Code)
