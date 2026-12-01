import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import math
office_energy_data = [
    {"day": "2024-07-01", "indoor_temp": 24.5, "humidity": 45, "outdoor_temp": 31.0, "employee_count": 38, "device_usage_hours": 8.5, "energy_kwh": 268},
    {"day": "2024-07-02", "indoor_temp": 25.0, "humidity": 48, "outdoor_temp": 33.0, "employee_count": 41, "device_usage_hours": 9.0, "energy_kwh": 281},
    {"day": "2024-07-03", "indoor_temp": 23.5, "humidity": 42, "outdoor_temp": 29.0, "employee_count": 35, "device_usage_hours": 7.5, "energy_kwh": 245},
    {"day": "2024-07-04", "indoor_temp": 26.0, "humidity": 50, "outdoor_temp": 34.5, "employee_count": 44, "device_usage_hours": 9.5, "energy_kwh": 296},
    {"day": "2024-07-05", "indoor_temp": 24.0, "humidity": 46, "outdoor_temp": 30.0, "employee_count": 37, "device_usage_hours": 8.0, "energy_kwh": 258},
    {"day": "2024-07-06", "indoor_temp": 23.0, "humidity": 43, "outdoor_temp": 28.0, "employee_count": 22, "device_usage_hours": 5.0, "energy_kwh": 185},
    {"day": "2024-07-07", "indoor_temp": 22.5, "humidity": 41, "outdoor_temp": 27.0, "employee_count": 15, "device_usage_hours": 3.5, "energy_kwh": 148},
    {"day": "2024-07-08", "indoor_temp": 25.5, "humidity": 49, "outdoor_temp": 34.0, "employee_count": 43, "device_usage_hours": 9.5, "energy_kwh": 294},
    {"day": "2024-07-09", "indoor_temp": 26.0, "humidity": 52, "outdoor_temp": 35.0, "employee_count": 46, "device_usage_hours": 10.0, "energy_kwh": 305},
    {"day": "2024-07-10", "indoor_temp": 24.5, "humidity": 47, "outdoor_temp": 32.0, "employee_count": 39, "device_usage_hours": 8.5, "energy_kwh": 273},
    {"day": "2024-07-11", "indoor_temp": 25.0, "humidity": 48, "outdoor_temp": 33.5, "employee_count": 42, "device_usage_hours": 9.0, "energy_kwh": 287},
    {"day": "2024-07-12", "indoor_temp": 26.5, "humidity": 53, "outdoor_temp": 36.0, "employee_count": 48, "device_usage_hours": 10.5, "energy_kwh": 318},
    {"day": "2024-07-13", "indoor_temp": 23.5, "humidity": 44, "outdoor_temp": 29.5, "employee_count": 24, "device_usage_hours": 5.5, "energy_kwh": 195},
    {"day": "2024-07-14", "indoor_temp": 22.0, "humidity": 40, "outdoor_temp": 26.5, "employee_count": 16, "device_usage_hours": 3.0, "energy_kwh": 140},
    {"day": "2024-07-15", "indoor_temp": 25.5, "humidity": 50, "outdoor_temp": 34.5, "employee_count": 45, "device_usage_hours": 9.5, "energy_kwh": 299},
    {"day": "2024-07-16", "indoor_temp": 26.0, "humidity": 51, "outdoor_temp": 35.5, "employee_count": 47, "device_usage_hours": 10.0, "energy_kwh": 310},
    {"day": "2024-07-17", "indoor_temp": 25.0, "humidity": 47, "outdoor_temp": 32.5, "employee_count": 40, "device_usage_hours": 8.5, "energy_kwh": 278},
    {"day": "2024-07-18", "indoor_temp": 27.0, "humidity": 55, "outdoor_temp": 37.0, "employee_count": 50, "device_usage_hours": 11.0, "energy_kwh": 329},
    {"day": "2024-07-19", "indoor_temp": 24.0, "humidity": 45, "outdoor_temp": 30.5, "employee_count": 36, "device_usage_hours": 7.5, "energy_kwh": 252},
    {"day": "2024-07-20", "indoor_temp": 23.0, "humidity": 42, "outdoor_temp": 28.0, "employee_count": 20, "device_usage_hours": 4.5, "energy_kwh": 172}
]


new_day = pd.DataFrame([{
    "indoor_temp": 25.5,
    "humidity": 47,
    "outdoor_temp": 32.0,
    "employee_count": 42,
    "device_usage_hours": 9.2
}])
df = pd.DataFrame(office_energy_data)

#FONKSIYONLAR
def nem_kontrol(df):
    invalid_humidity = df[(df["humidity"]<0) | (df["humidity"]>100)]
    if not invalid_humidity.empty:
        print("Nem oranı hatalı satırlar:")
        return invalid_humidity
    else:
        return "Nem oranı hatalı satır yok."

def veri_dogrula(df):
    df.info()
    negative_values = df.select_dtypes(include="number") < 0
    missing_values = df.isna()
    hatali_satirlar = df[negative_values.any(axis=1) | missing_values.any(axis=1)]
    if not hatali_satirlar.empty:
        print("Negatif/mantıksız satırlar:")
        return hatali_satirlar
    else:
        return "Negatif/mantıksız satır yok."
    
def veri_hazirla(df):
    X = df.drop(columns = ["energy_kwh", "day"])
    y = df["energy_kwh"]
    return X,y

def tr_te_split(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state = 42)
    return X_tr, X_te, y_tr, y_te

def model_egit(X_tr, y_tr):
    model = LinearRegression()
    model.fit(X_tr, y_tr)
    return model


def tahmin_uret(model, X_te, new_day):
    x_predictions = model.predict(X_te)
    new_prediction = model.predict(new_day)
    return x_predictions, new_prediction

def performans_olcumu(y_te, y_pred):
    toplam=0
    for veri in range(len(y_te)):
        fark = y_te.iloc[veri] - y_pred[veri]
        toplam += abs(fark)
    mae = toplam/len(y_te)
    toplam = 0
    for veri in range(len(y_te)):
        hata = y_te.iloc[veri] - y_pred[veri]
        hatakare = hata**2
        toplam += hatakare
    mse = toplam/len(y_te)
    rmse = math.sqrt(mse)
    return mae, mse, rmse

def performans_yorum(rmse):
    if rmse<5:
        return "Model oldukça başarılı görünüyor." 
    elif rmse<10:
        return "Model kullanılabilir, ancak daha fazla veri ile geliştirilebilir."
    else:
        return "Modelin doğruluğu düşük, feature seçimi veya veri kalitesi gözden geçirilmeli."

def karsilastir(y_te, y_pred):
    sonuc_df = pd.DataFrame({
        "Gerçek Değer": y_te.reset_index(drop=True),
        "Tahmin Değeri": y_pred
    })
    return sonuc_df

def yorum(mae, rmse, korelasyon):
    print("\n--- OPERASYONEL DEĞERLENDİRME ---")

    print("\n1. Modelin kullanılabilirliği:")
    print("Model, günlük enerji tüketimini tahmin ederek "
          "ofis enerji planlamasına yardımcı olabilir.")

    print("\n2. Tahmin hatasının etkisi:")
    print(f"MAE: {mae:.2f} kWh")
    print(f"RMSE: {rmse:.2f} kWh")

    if rmse <= 5:
        print("Tahmin hatası belirlenen tolerans sınırları içerisinde.")
    else:
        print("Tahmin hatası belirlenen tolerans sınırını aşıyor.")

    print("\n3. Enerji tüketimini etkileyen değişkenler:")
    etkiler = korelasyon.drop("energy_kwh").sort_values(ascending=False)
    print(etkiler)
#AKIS
print(veri_dogrula(df))
print(nem_kontrol(df))
X, y = veri_hazirla(df)
X_tr, X_te, y_tr, y_te = tr_te_split(X, y)
print("Veri, eğitim ve test olarak ayrılıyor...")
print("Eğitim seti boyutu:", X_tr.shape[0])
print("Test seti boyutu:", X_te.shape[0])
model = model_egit(X_tr, y_tr)
print("Model eğitiliyor...")
print(f"Model öğrenme skoru: {model.score(X_tr,y_tr)}")
print(f"Model test skoru: {model.score(X_te,y_te)}")

x_predictions, new_prediction = tahmin_uret(model, X_te, new_day)
print("Test verileriyle tahmin yapılıyor...")
print("Test tahminleri:", x_predictions.round(2))
print("Örnek veriyle tahmin yapılıyor...")
print("Yeni günün enerji tahmini:", new_prediction[0].round(2))
mae, mse, rmse = performans_olcumu(y_te, x_predictions)
print("MAE(modelin ortalama yanılma oranı):", mae.round(2))
print("MSE(modelin büyük hatalara karşı duyarlılığının karesi):", mse.round(2))
print("RMSE(modelin büyük hatalara karşı duyarlılığı):", round(rmse, 2))
performans = performans_yorum(rmse)
print(f"RMSE değerine göre: {performans}")
rapor = karsilastir(y_te, x_predictions)
print(rapor)
korelasyon = df.corr(numeric_only=True)["energy_kwh"]
yorum = yorum(mae, rmse, korelasyon)
print(yorum)
