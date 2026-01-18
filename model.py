import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# dataset dummy gofood (contoh)
data = {
    "is_discount": [0, 1, 0, 1, 1],
    "discount_price": [0, 5000, 0, 10000, 7000],
    "final_price": [25000, 20000, 30000, 18000, 22000]
}

df = pd.DataFrame(data)

X = df[["is_discount", "discount_price"]]
y = df["final_price"]

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model berhasil disimpan sebagai model.pkl")

