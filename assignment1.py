import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("agriculture_ml_dataset_cw.csv")

# Q1

print(df.shape)
print(df.columns)
print(df.head(10))


# Q2

print(df.dtypes)
print(df.isnull().sum())


# Q3

print(df.describe())


# Q4

plt.hist(df["Rainfall"].dropna())
plt.show()

plt.hist(df["Temperature"].dropna())
plt.show()

plt.hist(df["Humidity"].dropna())
plt.show()

plt.hist(df["Yield"])
plt.show()


# Q5

print(df["Crop_Type"].value_counts())

sns.countplot(x="Crop_Type", data=df)
plt.show()


# Q6

print(df["Soil_Type"].value_counts())

sns.countplot(x="Soil_Type", data=df)
plt.show()


# Q7

plt.hist(df["Yield"])
plt.show()


# Q8

plt.scatter(df["Rainfall"], df["Yield"])
plt.xlabel("Rainfall")
plt.ylabel("Yield")
plt.show()

plt.scatter(df["Nitrogen"], df["Yield"])
plt.xlabel("Nitrogen")
plt.ylabel("Yield")
plt.show()


# Q9

numerical = df.select_dtypes(include=np.number)

corr_matrix = numerical.corr()

print(corr_matrix)

sns.heatmap(corr_matrix, annot=True)
plt.show()

print(corr_matrix["Yield"].sort_values(ascending=False))


# Q10

print(df.groupby("Crop_Type")["Yield"].mean())

print(df.groupby("Soil_Type")["Yield"].mean())


# Q11

categorical_cols = df.select_dtypes(include="object").columns

print(categorical_cols)

df_encoded = pd.get_dummies(df, columns=categorical_cols)

print(df_encoded.head())


# Q12

X = df_encoded.drop("Yield", axis=1)
y = df_encoded["Yield"]

print(X.head())
print(y.head())


# Q13

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)


# Q14

from sklearn.linear_model import LinearRegression

X_train = X_train.fillna(X_train.mean())
X_test = X_test.fillna(X_test.mean())

model = LinearRegression()

model.fit(X_train, y_train)

print(model.intercept_)

coef = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_
})

print(coef)

print(coef.sort_values(by="Coefficient", ascending=False).head(1))
```

Q1
Rows = 2020
Columns = 11

Q2
Missing values are present in:

* Soil_Type
* Irrigation
* Rainfall
* Temperature
* Humidity
* Nitrogen

Q3
Highest mean = Rainfall
Highest standard deviation = Rainfall

Q4
Rainfall:

* Values are spread over a wide range.
* Most values are concentrated near the center.

Temperature:

* Distribution is nearly symmetric.
* Most values lie around the middle.

Humidity:

* Most observations are concentrated around average values.
* No strong skewness.

Yield:

* Distribution is approximately normal.
* No major outliers are visible.

Q7

* Distribution is approximately normal.
* No noticeable outliers.

Q12
Target variable = Yield

Q13
Training data = 80%
Testing data = 20%

For Q5, Q6, Q8, Q9, Q10 and Q14, write whatever comes first in the output produced by the code.
