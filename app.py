
import io, os, json, time, tempfile, textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, confusion_matrix, classification_report)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_classification, make_moons

st.set_page_config(page_title="AgriSense ML Lab", page_icon="🌱", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.5rem;max-width:1450px}
.hero{padding:1.4rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#123c2d,#26734d);color:white}
.hero h1{font-size:2.25rem;margin:0}.hero p{opacity:.9;margin:.35rem 0 0}
.metric-card{border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:12px}
div[data-testid="stMetric"]{background:rgba(128,128,128,.06);padding:12px;border-radius:10px}
</style>
""", unsafe_allow_html=True)

EXPERIMENTS = [
("Linear Regression","Train a regression model on farm records and estimate crop yield."),
("Linear Classification","Classify farm conditions into crop suitability groups."),
("TensorFlow Basics","Explore tensors, constants, operations and tensor shapes."),
("Variables & Placeholders","Use TensorFlow variables and function input signatures for dynamic inputs."),
("Neural Network","Train a feed-forward neural network on a non-linear classification dataset."),
("TensorFlow Regression","Train a TensorFlow neural network to predict crop yield."),
("TensorFlow Classification","Train a TensorFlow classifier and inspect its confusion matrix."),
("Regression Model","Compare a polynomial regression model with a linear baseline."),
("Linear Classifier","Train a linear decision-boundary classifier and visualize its regions."),
("Save & Load Model","Train, save, reload and verify a TensorFlow model."),
("CNN Fashion-MNIST","Train a convolutional neural network on Fashion-MNIST images."),
("GRU","Forecast a synthetic crop-yield time series using a GRU network."),
("LSTM","Forecast a synthetic crop-yield time series using an LSTM network."),
("RNN","Forecast a synthetic crop-yield time series using a SimpleRNN network.")
]

CODE = {
"Linear Regression": """from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X = farm_df.drop(columns=["yield_tons_acre"])
y = farm_df["yield_tons_acre"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(predictions[:5])""",
"Linear Classification": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=600, n_features=6,
                           n_informative=4, n_redundant=0,
                           n_classes=3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
predictions = model.predict(X_test)""",
"TensorFlow Basics": """import tensorflow as tf
a = tf.constant([[1., 2.], [3., 4.]])
b = tf.constant([[5., 6.], [7., 8.]])
result = tf.matmul(a, b)
print("Tensor:", result.numpy())
print("Shape:", result.shape)""",
"Variables & Placeholders": """import tensorflow as tf
weight = tf.Variable(2.0, name="weight")
bias = tf.Variable(1.0, name="bias")

@tf.function(input_signature=[tf.TensorSpec(shape=[None], dtype=tf.float32)])
def predict(x):
    return weight * x + bias

print(predict(tf.constant([1., 2., 3.])).numpy())""",
"Neural Network": """import tensorflow as tf
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy",
              metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=12,
                    validation_split=0.2, verbose=0)""",
"TensorFlow Regression": """import tensorflow as tf
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
history = model.fit(X_train, y_train, epochs=25,
                    validation_split=0.2, verbose=0)""",
"TensorFlow Classification": """import tensorflow as tf
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.15),
    tf.keras.layers.Dense(3, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=18,
                    validation_split=0.2, verbose=0)""",
"Regression Model": """from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression

model = make_pipeline(PolynomialFeatures(degree=2),
                      LinearRegression())
model.fit(X_train, y_train)
predictions = model.predict(X_test)""",
"Linear Classifier": """from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)""",
"Save & Load Model": """import tensorflow as tf
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(12, activation="relu"),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse")
model.fit(X_train, y_train, epochs=8, verbose=0)
model.save("agrisense_saved_model.keras")
restored = tf.keras.models.load_model("agrisense_saved_model.keras")
print(restored.predict(X_test[:3]))""",
"CNN Fashion-MNIST": """import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(16, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.fit(x_train[..., None], y_train, epochs=3, verbose=0)""",
"GRU": """model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(window, 1)),
    tf.keras.layers.GRU(24),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse")
history = model.fit(X_train, y_train, epochs=12, verbose=0)""",
"LSTM": """model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(window, 1)),
    tf.keras.layers.LSTM(24),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse")
history = model.fit(X_train, y_train, epochs=12, verbose=0)""",
"RNN": """model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(window, 1)),
    tf.keras.layers.SimpleRNN(24),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer="adam", loss="mse")
history = model.fit(X_train, y_train, epochs=12, verbose=0)"""
}

def get_tf():
    try:
        import tensorflow as tf
        return tf
    except Exception:
        return None

def farm_data(upload):
    if upload is not None:
        df = pd.read_csv(upload)
    else:
        df = pd.read_csv(Path(__file__).parent / "datasets" / "farm_records.csv")
    required = {"yield_tons_acre"}
    if not required.issubset(df.columns):
        st.error("Uploaded farm CSV must include a numeric 'yield_tons_acre' target column.")
        st.stop()
    df = df.select_dtypes(include=[np.number]).dropna()
    if len(df) < 20 or "yield_tons_acre" not in df:
        st.error("Please provide at least 20 complete numeric rows and the yield_tons_acre column.")
        st.stop()
    return df

def show_df(df, label="Dataset preview"):
    st.markdown(f"**{label}**")
    st.dataframe(df.head(8), use_container_width=True)
    st.caption(f"{len(df):,} rows · {len(df.columns)} columns")

def plot_line(values, title, ylabel="Value"):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(values, marker="o", linewidth=2)
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
    ax.grid(alpha=.25); st.pyplot(fig); plt.close(fig)

def plot_regression(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_true, y_pred, alpha=.7)
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set_xlabel("Actual yield (tons/acre)"); ax.set_ylabel("Predicted yield")
    ax.set_title("Actual vs predicted crop yield"); ax.grid(alpha=.2)
    st.pyplot(fig); plt.close(fig)

def metrics_reg(y, p):
    c1,c2,c3 = st.columns(3)
    c1.metric("MAE", f"{mean_absolute_error(y,p):.3f}")
    c2.metric("MSE", f"{mean_squared_error(y,p):.3f}")
    c3.metric("R²", f"{r2_score(y,p):.3f}")

def confusion(y, p, labels=None):
    cm = confusion_matrix(y, p)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_title("Confusion matrix"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_xticks(range(len(cm))); ax.set_yticks(range(len(cm)))
    if labels is not None:
        ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]): ax.text(j, i, str(cm[i,j]), ha="center", va="center")
    fig.colorbar(im, ax=ax); st.pyplot(fig); plt.close(fig)

def run_experiment(name, farm_df, epochs):
    tf = get_tf()
    if name in ("Linear Regression", "TensorFlow Regression", "Regression Model"):
        X = farm_df.drop(columns=["yield_tons_acre"]).to_numpy(dtype="float32")
        y = farm_df["yield_tons_acre"].to_numpy(dtype="float32")
        Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.2,random_state=42)
        scaler = StandardScaler(); Xtr=scaler.fit_transform(Xtr); Xte=scaler.transform(Xte)
        if name == "Linear Regression":
            model=LinearRegression().fit(Xtr,ytr); pred=model.predict(Xte)
        elif name == "Regression Model":
            from sklearn.preprocessing import PolynomialFeatures
            from sklearn.pipeline import make_pipeline
            model=make_pipeline(PolynomialFeatures(2),LinearRegression()).fit(Xtr,ytr)
            pred=model.predict(Xte)
        else:
            if tf is None: raise RuntimeError("TensorFlow is not installed. Install requirements.txt and restart.")
            model=tf.keras.Sequential([tf.keras.layers.Input(shape=(Xtr.shape[1],)),
                tf.keras.layers.Dense(32,activation="relu"),tf.keras.layers.Dense(16,activation="relu"),
                tf.keras.layers.Dense(1)])
            model.compile(optimizer="adam",loss="mse",metrics=["mae"])
            hist=model.fit(Xtr,ytr,epochs=epochs,validation_split=.2,verbose=0)
            pred=model.predict(Xte,verbose=0).ravel()
            st.markdown("**Training loss**"); plot_line(hist.history["loss"],"Training loss","MSE")
        st.markdown("**Test-set metrics**"); metrics_reg(yte,pred)
        out=pd.DataFrame({"Actual":yte[:12].round(3),"Predicted":pred[:12].round(3)})
        st.dataframe(out,use_container_width=True); plot_regression(yte,pred)
        st.success("Model trained and evaluated on a held-out test set.")
        st.info("Interpretation: lower MAE/MSE indicate smaller prediction errors; R² closer to 1 indicates that the model explains more variation in yield.")
        return

    if name in ("Linear Classification","TensorFlow Classification","Neural Network","Linear Classifier"):
        if name == "Linear Classification" or name == "TensorFlow Classification":
            X,y=make_classification(n_samples=700,n_features=6,n_informative=4,n_redundant=0,
                                    n_classes=3,n_clusters_per_class=1,random_state=42)
        else:
            X,y=make_moons(n_samples=700,noise=.22,random_state=42)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        scaler=StandardScaler(); Xtr=scaler.fit_transform(Xtr); Xte=scaler.transform(Xte)
        if name in ("Linear Classification","Linear Classifier"):
            model=LogisticRegression(max_iter=1000).fit(Xtr,ytr); pred=model.predict(Xte)
        else:
            if tf is None: raise RuntimeError("TensorFlow is not installed. Install requirements.txt and restart.")
            if name == "Neural Network":
                model=tf.keras.Sequential([tf.keras.layers.Input(shape=(Xtr.shape[1],)),
                    tf.keras.layers.Dense(16,activation="relu"),tf.keras.layers.Dense(8,activation="relu"),
                    tf.keras.layers.Dense(1,activation="sigmoid")])
                model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
                hist=model.fit(Xtr,ytr,epochs=epochs,validation_split=.2,verbose=0)
                pred=(model.predict(Xte,verbose=0).ravel()>=.5).astype(int)
            else:
                model=tf.keras.Sequential([tf.keras.layers.Input(shape=(Xtr.shape[1],)),
                    tf.keras.layers.Dense(32,activation="relu"),tf.keras.layers.Dropout(.15),
                    tf.keras.layers.Dense(3,activation="softmax")])
                model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
                hist=model.fit(Xtr,ytr,epochs=epochs,validation_split=.2,verbose=0)
                pred=np.argmax(model.predict(Xte,verbose=0),axis=1)
            plot_line(hist.history["accuracy"],"Training accuracy","Accuracy")
        st.metric("Test accuracy",f"{accuracy_score(yte,pred):.3f}")
        confusion(yte,pred)
        st.code(classification_report(yte,pred,zero_division=0),language="text")
        st.success("Classifier trained; predictions and evaluation are from the test split.")
        st.info("Interpretation: the diagonal of the confusion matrix counts correct classifications. Off-diagonal values show which classes are confused.")
        return

    if name == "TensorFlow Basics":
        if tf is None: raise RuntimeError("TensorFlow is not installed. Install requirements.txt and restart.")
        a=tf.constant([[1.,2.],[3.,4.]])
        b=tf.constant([[5.,6.],[7.,8.]])
        result=tf.matmul(a,b)
        st.write("Tensor A",a.numpy()); st.write("Tensor B",b.numpy())
        st.write("A × B",result.numpy()); st.metric("Result tensor shape",str(result.shape))
        st.success("TensorFlow executed matrix multiplication successfully.")
        st.info("TensorFlow tensors are multidimensional arrays. Matrix multiplication combines rows of A with columns of B.")
        return

    if name == "Variables & Placeholders":
        if tf is None: raise RuntimeError("TensorFlow is not installed. Install requirements.txt and restart.")
        weight=tf.Variable(2.0,name="weight"); bias=tf.Variable(1.0,name="bias")
        @tf.function(input_signature=[tf.TensorSpec(shape=[None],dtype=tf.float32)])
        def predict(x): return weight*x+bias
        x=tf.constant([1.,2.,3.,4.])
        st.write("Input values",x.numpy()); st.write("Weight",float(weight.numpy()),"Bias",float(bias.numpy()))
        st.write("Output",predict(x).numpy())
        st.success("A traced TensorFlow function accepted a variable-length input tensor.")
        st.info("TensorFlow 2 uses eager tensors and tf.function signatures rather than the removed TensorFlow 1.x placeholder/session workflow.")
        return

    if name == "Save & Load Model":
        if tf is None: raise RuntimeError("TensorFlow is not installed. Install requirements.txt and restart.")
        X=farm_df.drop(columns=["yield_tons_acre"]).to_numpy(dtype="float32")[:,:4]
        y=farm_df["yield_tons_acre"].to_numpy(dtype="float32")
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
        sc=StandardScaler(); Xtr=sc.fit_transform(Xtr); Xte=sc.transform(Xte)
        model=tf.keras.Sequential([tf.keras.layers.Input(shape=(4,)),tf.keras.layers.Dense(12,activation="relu"),tf.keras.layers.Dense(1)])
        model.compile(optimizer="adam",loss="mse"); model.fit(Xtr,ytr,epochs=epochs,verbose=0)
        before=model.predict(Xte[:5],verbose=0)
        path=Path(tempfile.gettempdir())/"agrisense_saved_model.keras"
        model.save(path)
        restored=tf.keras.models.load_model(path)
        after=restored.predict(Xte[:5],verbose=0)
        st.write("Predictions before save",before.ravel().round(3))
        st.write("Predictions after reload",after.ravel().round(3))
        st.metric("Maximum reload difference",f"{float(np.max(np.abs(before-after))):.8f}")
        st.success(f"Model saved and reloaded successfully: {path.name}")
        st.info("Matching predictions before and after loading demonstrate that the saved model preserves its learned weights and architecture.")
        return

    if name == "CNN Fashion-MNIST":
        if tf is None: raise RuntimeError("TensorFlow is not installed. Install requirements.txt and restart.")
        try:
            (xtr,ytr),(xte,yte)=tf.keras.datasets.fashion_mnist.load_data()
            source="Fashion-MNIST (Keras dataset; first 12,000 training and 2,000 test images used)"
        except Exception:
            # Offline fallback: small generated grayscale shapes, clearly identified as synthetic.
            st.warning("Fashion-MNIST download was unavailable. Running the CNN on a generated image-pattern dataset instead.")
            def shapes(count):
                X=np.zeros((count,28,28),dtype="float32"); y=np.arange(count)%3
                for i,c in enumerate(y):
                    if c==0: X[i,7:21,7:21]=.8
                    elif c==1:
                        for k in range(5,23): X[i,k,k]=1; X[i,k,27-k]=1
                    else: X[i,12:16,3:25]=.9; X[i,3:25,12:16]=.9
                    X[i]+=np.random.default_rng(i).normal(0,.04,(28,28))
                return np.clip(X,0,1),y
            xtr,ytr=shapes(1200); xte,yte=shapes(300); source="Synthetic grayscale shape images (offline fallback)"
        xtr=xtr[:12000].astype("float32")/255.0 if xtr.max()>1 else xtr[:12000]
        ytr=ytr[:len(xtr)]; xte=xte[:2000].astype("float32")/255.0 if xte.max()>1 else xte[:2000]
        yte=yte[:len(xte)]
        if xtr.ndim==3: xtr=xtr[...,None]; xte=xte[...,None]
        classes=int(np.max(ytr))+1
        model=tf.keras.Sequential([tf.keras.layers.Input(shape=xtr.shape[1:]),
            tf.keras.layers.Conv2D(16,3,activation="relu"),tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),tf.keras.layers.Dense(48,activation="relu"),
            tf.keras.layers.Dense(classes,activation="softmax")])
        model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        hist=model.fit(xtr,ytr,epochs=min(epochs,4),batch_size=128,validation_split=.1,verbose=0)
        loss,acc=model.evaluate(xte,yte,verbose=0)
        st.caption(f"Dataset: {source}")
        c1,c2=st.columns(2); c1.metric("Test accuracy",f"{acc:.3f}"); c2.metric("Test loss",f"{loss:.3f}")
        plot_line(hist.history["accuracy"],"CNN training accuracy","Accuracy")
        pred=np.argmax(model.predict(xte[:12],verbose=0),axis=1)
        st.dataframe(pd.DataFrame({"Actual label":yte[:12],"Predicted label":pred}),use_container_width=True)
        fig,axs=plt.subplots(1,5,figsize=(10,2))
        for i,ax in enumerate(axs):
            ax.imshow(xte[i].squeeze(),cmap="gray"); ax.set_title(f"Pred: {pred[i]}"); ax.axis("off")
        st.pyplot(fig); plt.close(fig)
        st.success("CNN training and image predictions completed.")
        st.info("Convolution layers learn local image patterns; pooling reduces spatial size before the dense classification layers.")
        return

    if name in ("GRU","LSTM","RNN"):
        if tf is None: raise RuntimeError("TensorFlow is not installed. Install requirements.txt and restart.")
        rng=np.random.default_rng(17)
        t=np.arange(0,420)
        series=2.5+0.012*t+0.7*np.sin(t/13)+0.25*np.sin(t/4)+rng.normal(0,.12,len(t))
        window=18
        X=np.array([series[i-window:i] for i in range(window,len(series))],dtype="float32")[...,None]
        y=np.array([series[i] for i in range(window,len(series))],dtype="float32")
        split=int(len(X)*.8); Xtr,Xte=X[:split],X[split:]; ytr,yte=y[:split],y[split:]
        layer={"GRU":tf.keras.layers.GRU,"LSTM":tf.keras.layers.LSTM,"RNN":tf.keras.layers.SimpleRNN}[name]
        model=tf.keras.Sequential([tf.keras.layers.Input(shape=(window,1)),layer(24),tf.keras.layers.Dense(1)])
        model.compile(optimizer="adam",loss="mse")
        hist=model.fit(Xtr,ytr,epochs=epochs,batch_size=16,validation_split=.15,verbose=0)
        pred=model.predict(Xte,verbose=0).ravel()
        c1,c2=st.columns(2); c1.metric("Test MAE",f"{mean_absolute_error(yte,pred):.3f}"); c2.metric("Test RMSE",f"{mean_squared_error(yte,pred)**.5:.3f}")
        plot_line(hist.history["loss"],f"{name} training loss","MSE")
        fig,ax=plt.subplots(figsize=(8,3.5)); ax.plot(yte,label="Actual"); ax.plot(pred,label="Predicted"); ax.set_title(f"{name}: next-step forecast"); ax.legend(); ax.grid(alpha=.2)
        st.pyplot(fig); plt.close(fig)
        st.dataframe(pd.DataFrame({"Actual":yte[:10].round(3),"Predicted":pred[:10].round(3)}),use_container_width=True)
        st.success(f"{name} network trained and forecast the held-out time-series segment.")
        st.info(f"{name} processes sequential windows to learn temporal patterns. This lab uses a reproducible synthetic seasonal yield-like series, not measured farm history.")
        return

def main():
    st.markdown('<div class="hero"><h1>🌱 AgriSense ML Lab</h1><p>Interactive Machine Learning & Deep Learning Demonstrations · 14 experiments · Live execution</p></div>',unsafe_allow_html=True)
    st.write("")
    with st.sidebar:
        st.header("Lab controls")
        selected=st.radio("Select an experiment", [f"{i+1}. {x[0]}" for i,x in enumerate(EXPERIMENTS)])
        st.divider()
        upload=st.file_uploader("Use your own farm CSV (optional)",type=["csv"])
        epochs=st.slider("Training epochs",3,30,10)
        st.caption("TensorFlow experiments require TensorFlow installed. CNN may download Fashion-MNIST on first run.")
        st.divider()
        st.markdown("**Dataset**")
        st.caption("Default: datasets/farm_records.csv")
    idx=int(selected.split(".")[0])-1
    name,aim=EXPERIMENTS[idx]
    st.title(f"{idx+1}. {name}")
    st.markdown(f"**Aim:** {aim}")
    st.markdown("### Dataset")
    try:
        df=farm_data(upload)
        if name in ("Linear Regression","TensorFlow Regression","Regression Model","Save & Load Model"):
            show_df(df)
            st.caption("Target column: yield_tons_acre · Default dataset is generated sample farm data for demonstration. Replace it with validated AgriSense records when available.")
        elif name == "CNN Fashion-MNIST":
            st.write("Fashion-MNIST: 28×28 grayscale clothing images with 10 classes (downloaded by Keras at run time). Offline fallback is clearly labelled if unavailable.")
            st.write("Class labels: T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot.")
        elif name in ("GRU","LSTM","RNN"):
            st.write("A reproducible synthetic seasonal time series is generated during execution. A sliding window of 18 time steps predicts the next value.")
            show_df(pd.DataFrame({"time_step":np.arange(10),"series_value":2.5+.012*np.arange(10)+.7*np.sin(np.arange(10)/13)}))
        elif name in ("Linear Classification","TensorFlow Classification"):
            X,y=make_classification(n_samples=700,n_features=6,n_informative=4,n_redundant=0,n_classes=3,random_state=42)
            show_df(pd.DataFrame(X,columns=[f"feature_{i+1}" for i in range(6)]).assign(class_label=y))
        elif name in ("Neural Network","Linear Classifier"):
            X,y=make_moons(n_samples=700,noise=.22,random_state=42)
            show_df(pd.DataFrame(X,columns=["feature_1","feature_2"]).assign(class_label=y))
        else:
            st.write("Small in-memory tensors and deterministic values are created by the experiment at execution time.")
        st.markdown("### Python / TensorFlow code")
        st.code(CODE[name],language="python")
        left,right=st.columns([1,3])
        with left:
            run=st.button("▶ Run experiment",type="primary",use_container_width=True)
        with right:
            st.caption("Click Run to train/execute the model now. Results below are generated during this session, not screenshots.")
        if run:
            with st.spinner("Executing experiment…"):
                try:
                    run_experiment(name,df,epochs)
                except Exception as e:
                    st.error(f"Execution failed: {e}")
                    st.info("Check the setup instructions in README.md. For TensorFlow labs, install requirements.txt and restart Streamlit.")
        else:
            st.info("Ready to execute. Select **Run experiment** to generate live outputs, metrics and graphs.")
    except Exception as e:
        st.error(str(e))

if __name__ == "__main__":
    main()
