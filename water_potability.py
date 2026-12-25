# Su İçilebilirliği Tahmini (Water Potability Prediction)
# Veri seti: https://www.kaggle.com/datasets/adityakadiwal/water-potability
# Referans: Turkcell Geleceği Yazanlar - Uygulama Tabanlı Makine Öğrenimi, Eğitmen: Kaan Can Yılmaz
# Eğitimdeki proje adı: Dünya Su Kalitesi Tahmini
# https://gelecegiyazanlar.turkcell.com.tr/egitimler/uygulama-tabanli-makine-ogrenimi
# Eğitimdeki kod üzerinde bazı düzeltmeler yapılmıştır (bkz. README)


# %% Kesifsel Veri Analizi EDA
import pandas as pd # data processing
import seaborn as sns # visualization 
import matplotlib.pyplot as plt # visualization
import plotly.express as px # visualization

import missingno as msno # missing value analysis

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn import tree

df = pd.read_csv("water_potability.csv") 

describe = df.describe()

df.info()

"""
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 3276 entries, 0 to 3275
Data columns (total 10 columns):
 #   Column           Non-Null Count  Dtype  
---  ------           --------------  -----  
 0   ph               2785 non-null   float64
 1   Hardness         3276 non-null   float64
 2   Solids           3276 non-null   float64
 3   Chloramines      3276 non-null   float64
 4   Sulfate          2495 non-null   float64
 5   Conductivity     3276 non-null   float64
 6   Organic_carbon   3276 non-null   float64
 7   Trihalomethanes  3114 non-null   float64
 8   Turbidity        3276 non-null   float64
 9   Potability       3276 non-null   int64  
dtypes: float64(9), int64(1)
memory usage: 256.1 KB
"""

# dependent variable analysis (bagimli degisken analizi)
d = pd.DataFrame(df["Potability"].value_counts())
fig = px.pie(d, values= "count", names = ["Not Potable", "Potable"], hole = 0.35, opacity = 0.8,
             labels = {"label" : "Potability", "count": "Number of Samples" })
fig.update_layout(title = dict(text = "Pie Chart of Potability Feature"))
fig.update_traces(textposition = "outside", textinfo = "percent+label")
fig.show()

fig.write_html("potability_pie_chart.html")

# korelasyon analizi

sns.clustermap(df.corr(), cmap = "vlag", dendrogram_ratio = (0.1, 0.2), annot = True, linewidths=0.8, figsize= (10,10))
plt.savefig("images/correlation.png")
plt.show()

# distribution of features

non_potable = df.query("Potability == 0")
potable = df.query("Potability == 1")

plt.figure(figsize = (12,9))
for ax, col in enumerate(df.columns[:9]):
    plt.subplot(3,3,ax + 1)
    plt.title(col)
    sns.kdeplot(x = non_potable[col], label = "Non Potable")
    sns.kdeplot(x = potable[col], label = "Potable")
    plt.legend()
    
plt.tight_layout()
plt.savefig("images/distributions.png")
plt.show()

# missing value

msno.matrix(df)
plt.show()


# %% Preprocessing: missing value problem, train-test split, normalization

print(df.isnull().sum())

# train-test split

X = df.drop("Potability", axis = 1)  # independent değerler

y = df["Potability"] # target değeri potable or non-potable

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.3, random_state = 42)

# eksik degerler train setinin ortalamasi ile dolduruluyor (data leakage olmamasi icin split'ten sonra)

train_mean = X_train.mean()
X_train = X_train.fillna(train_mean)
X_test = X_test.fillna(train_mean)

print(X_train.isnull().sum())

# min-max normalization 0-1 (her sutun icin ayri)

x_train_max = X_train.max()
x_train_min = X_train.min()
X_train = (X_train - x_train_min)/(x_train_max - x_train_min)
X_test = (X_test - x_train_min)/(x_train_max - x_train_min)


# %% Modelling: decision tree and random forest 

models =[("DTC", DecisionTreeClassifier(max_depth=3, random_state=42)),
         ("RF", RandomForestClassifier(random_state=42))]

finalResult = [] # score
cmList = [] # confusion matrix list
for name, model in models:
    model.fit(X_train, y_train) # training

    model_result = model.predict(X_test) # prediction
    
    accuracy = accuracy_score(y_test, model_result)
    precision = precision_score(y_test, model_result)
    recall = recall_score(y_test, model_result)
    f1 = f1_score(y_test, model_result)
    finalResult.append((name, accuracy, precision, recall, f1))
    
    cm = confusion_matrix(y_test, model_result)
    cmList.append((name, cm))

print(finalResult)

for name, i  in cmList:
    plt.figure()
    sns.heatmap(i, annot = True, linewidths = 0.8, fmt = ".0f" )
    plt.title(name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("images/confusion_matrix_" + name + ".png")
    plt.show()

# %% Evaluation: decision tree visualization

dt_clf = models[0][1]

plt.figure(figsize = (25,20))
tree.plot_tree(dt_clf, feature_names = df.columns.tolist()[:-1],
               class_names = ["0", "1"],
                filled = True,
                precision = 5)

plt.show()                
               

# %% Hyperparameter tuning: random forest 


model_params = {
    "Random Forest":
        {
           "model": RandomForestClassifier(random_state=42),
           "params":
               {
                   "n_estimators": [10,50,100],
                   "max_features": ["sqrt", "log2", None],
                   "max_depth": list(range(1,21,3))
                   } 
        }
    }
    

cv = RepeatedStratifiedKFold(n_splits = 5, n_repeats = 2, random_state = 42)
scores = []

for model_name, params in model_params.items():
    
    rs = RandomizedSearchCV(params["model"], params["params"], cv = cv, n_iter = 10, random_state = 42)
    rs.fit(X_train, y_train)
    scores.append([model_name, dict(rs.best_params_), rs.best_score_])
    
print(scores)

# en iyi modelin test sonucu

best_result = rs.best_estimator_.predict(X_test)

print("Accuracy:", accuracy_score(y_test, best_result))
print("Precision:", precision_score(y_test, best_result))
print("Recall:", recall_score(y_test, best_result))
print("F1:", f1_score(y_test, best_result))
print(confusion_matrix(y_test, best_result))
