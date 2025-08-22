```python
import pandas as pd
import numpy as np
import keras
from keras.layers import Dense
from keras import Sequential
from keras.layers import LSTM
from keras.layers import Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

### Train Model


```python
combined_csv = np.empty((0, 3), float)
seq_length = 60
X = []
y = []
```


```python
filecounter = 14
for i in range(1, filecounter+1):
    fileName = f'results_NB{i}.MOV.csv'
    data = pd.read_csv(fileName, header=0).to_numpy()
    for j in range(0, len(data) - seq_length + 1, seq_length):
        X.append(data[j:j+seq_length, :3]) 
        y.append(0)
```


```python
filecounter = 13
for i in range(1, filecounter+1):
    fileName = f'results_WA{i}.mp4.csv'
    data = pd.read_csv(fileName, header=0).to_numpy()
    for j in range(0, len(data) - seq_length + 1, seq_length):
        X.append(data[j:j+seq_length, :3])
        y.append(1)
```


```python
X = np.array(X)
y = np.array(y)
num_samples, timesteps, num_features = X.shape
X_reshaped = X.reshape(-1, num_features)  # flatten across all sequences
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_reshaped)
X = X_scaled.reshape(num_samples, timesteps, num_features)
```


```python
train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```


```python
model = Sequential()
model.add(LSTM(32, return_sequences=True, input_shape=(seq_length, 3)))
model.add(Dropout(0.3))
model.add(LSTM(16, return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(1, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
hist = model.fit(train_X, train_y, epochs=3, batch_size=1, validation_split=0.2)
print(hist.history["accuracy"])
model.save('Bullying_Model.keras')
```

    Epoch 1/3


    /opt/anaconda3/envs/VikingHacks/lib/python3.12/site-packages/keras/src/layers/rnn/rnn.py:199: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
      super().__init__(**kwargs)


    [1m1762/1762[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m31s[0m 16ms/step - accuracy: 0.7277 - loss: 0.4467 - val_accuracy: 0.8821 - val_loss: 0.2552
    Epoch 2/3
    [1m1762/1762[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m30s[0m 17ms/step - accuracy: 0.8609 - loss: 0.2617 - val_accuracy: 0.9116 - val_loss: 0.1868
    Epoch 3/3
    [1m1762/1762[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m29s[0m 16ms/step - accuracy: 0.8709 - loss: 0.2252 - val_accuracy: 0.8685 - val_loss: 0.1870
    [0.8007945418357849, 0.854710578918457, 0.8728717565536499]



```python
loss, acc = model.evaluate(test_X, test_y, verbose=1)
print(f"Test Accuracy: {acc:.4f}")
```

    [1m18/18[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 8ms/step - accuracy: 0.8496 - loss: 0.2218
    Test Accuracy: 0.8439


### Test Model


```python
model = keras.models.load_model('Bullying_Model.keras')
```


```python
fileName = f'results_NB{1}.MOV.csv'
```


```python
data = pd.read_csv(fileName, header=0).to_numpy()
testX = np.empty((6120), float)

testX = data[:60, :3].reshape(1, 60, 3)

output = model.predict(testX, verbose=0)

if output[0][0] > 0.5: 
    print("**********************")
    print("* SUSPECTED BULLYING *")
    print("**********************")
else:
    print("**********************")
    print("* NO BULLYING SUSPECTED *")
    print("**********************")
```

    **********************
    * NO BULLYING SUSPECTED *
    **********************



```python

```
