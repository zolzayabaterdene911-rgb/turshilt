"""
Зээлийн оноо (Зээлийн оноо) тооцоолох загварыг сургах скрипт.

Энэ скрипт дараах алхмуудыг гүйцэтгэнэ:
  1. Excel файлаас түүхэн өгөгдлийг унших
  2. Өгөгдөл дэх алдаатай утгуудыг (0/хоосон орлого, 150-аас дээш нас,
     сөрөг харьцаа) олж, зохистой утгаар нөхөж цэвэрлэх
  3. Текст баганууд (Боловсрол, Ажлын төрөл, Барьцаа хөрөнгө)-ыг тоон
     утга болгож хөрвүүлэх бөгөөд хөрвүүлэлтийн зураглалыг хадгалах
     (ингэснээр веб хуудас дээрх шинэ хүний өгөгдлийг яг адилхан аргаар
     хөрвүүлж болно)
  4. RandomForest регрессийн загвар сургах
  5. Загварын алдааг (MAE) болон тайлбарлах чадварыг (R^2) тооцоолох
  6. Загвар, хөрвүүлэлтийн мэдээлэл, үнэлгээний үзүүлэлтүүдийг нэг файлд
     хамтад нь хадгалах (app.py үүнийг ачаалж ашиглана)
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "credit_data.xlsx"
MODEL_PATH = "model_bundle.joblib"

# Боловсролын түвшин эрэмбэтэй ангилал тул дараалалын дагуу тоо болгоно
# (жишээ нь Доктор зэрэг Бүрэн дунд боловсролоос "дээгүүр" гэсэн санааг агуулна)
EDUCATION_MAP = {
    "Бүрэн дунд": 0,
    "Бакалавр": 1,
    "Магистр": 2,
    "Доктор": 3,
}

# Ажлын төрөл хоорондоо эрэмбэгүй (nominal) ангилал тул нэг-халуун
# (one-hot) хөрвүүлэлт ашиглана — тоон дараалал зохиомлоор үүсгэхгүй
JOB_TYPES = ["Хувийн хэвшил", "Хувиараа", "Төрийн албан хаагч", "Оюутан", "Ажилгүй"]

# Барьцаа хөрөнгөтэй эсэхийг хоёртын (0/1) утга болгоно
COLLATERAL_MAP = {"Байхгүй": 0, "Байгаа": 1}

# Загварт орох тоон шинжүүд (Боловсрол болон Барьцаа аль хэдийн тоо болсон)
NUMERIC_FEATURES = [
    "Нас",
    "Боловсрол_код",
    "Ажилласан жил",
    "Сарын орлого",
    "Зээлийн үлдэгдэл",
    "Өр орлогын харьцаа",
    "Хугацаа хэтрүүлсэн тоо",
    "Идэвхтэй зээлийн тоо",
    "Зээлийн түүх сараар",
    "Барьцаатай эсэх",
]

TARGET = "Зээлийн оноо"


def clean_data(df):
    """Өгөгдөл дэх мэдэгдэж буй алдаануудыг олж, медиан утгаар нөхнө.

    Буцаах утга: цэвэрлэсэн DataFrame болон хэдэн мөр засагдсаныг
    харуулсан статистик dict (app.py дээр хэрэглэгчид харуулж болно).
    """
    df = df.copy()
    stats = {}

    # 1) Нас 150-аас их бол мэдээж алдаатай өгөгдөл (хүн 150 нас барихгүй).
    #    Зөв мөрүүдийн медиан насаар сольж нөхнө.
    bad_age = df["Нас"] > 150
    stats["Нас алдаатай мөрийн тоо"] = int(bad_age.sum())
    valid_age_median = df.loc[~bad_age, "Нас"].median()
    df.loc[bad_age, "Нас"] = valid_age_median

    # 2) Сарын орлого хоосон (NaN) эсвэл яг 0 бол алдаатай гэж үзнэ
    #    (0 орлоготой хүн зээлийн үнэлгээнд бодит утгагүй өгөгдөл гэж үзнэ).
    #    Орлого нь ажлын төрлөөс ихээхэн хамаардаг тул ерөнхий медианы
    #    оронд АЖЛЫН ТӨРЛӨӨР бүлэглэсэн медианаар нөхнө — энэ нь илүү
    #    үнэн зөв нөхөлт өгнө.
    bad_income = df["Сарын орлого"].isna() | (df["Сарын орлого"] == 0)
    stats["Орлого алдаатай мөрийн тоо"] = int(bad_income.sum())
    income_median_by_job = df.loc[~bad_income].groupby("Ажлын төрөл")["Сарын орлого"].median()
    df.loc[bad_income, "Сарын орлого"] = df.loc[bad_income, "Ажлын төрөл"].map(income_median_by_job)

    # 3) Өр/орлогын харьцаа сөрөг утгатай (жишээ нь -1) бол физикийн хувьд
    #    боломжгүй тул алдаатай/дутуу гэж үзээд медианаар нөхнө.
    bad_ratio = df["Өр орлогын харьцаа"] < 0
    stats["Харьцаа алдаатай мөрийн тоо"] = int(bad_ratio.sum())
    valid_ratio_median = df.loc[~bad_ratio, "Өр орлогын харьцаа"].median()
    df.loc[bad_ratio, "Өр орлогын харьцаа"] = valid_ratio_median

    return df, stats


def encode_features(df):
    """Текст баганыг тоон утга болгож хөрвүүлнэ."""
    df = df.copy()
    df["Боловсрол_код"] = df["Боловсрол"].map(EDUCATION_MAP)
    df["Барьцаатай эсэх"] = df["Барьцаа хөрөнгө"].map(COLLATERAL_MAP)

    # Ажлын төрөл бүрийг тусдаа 0/1 багана болгоно (нэг-халуун хөрвүүлэлт)
    for job in JOB_TYPES:
        df[f"ажил_{job}"] = (df["Ажлын төрөл"] == job).astype(int)

    return df


def build_feature_columns():
    job_columns = [f"ажил_{job}" for job in JOB_TYPES]
    return NUMERIC_FEATURES + job_columns


def main():
    raw_df = pd.read_excel(DATA_PATH)

    clean_df, clean_stats = clean_data(raw_df)
    encoded_df = encode_features(clean_df)

    feature_columns = build_feature_columns()
    X = encoded_df[feature_columns]
    y = encoded_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # RandomForest ашиглах болсон шалтгаан: тоон болон ангилалын шинжүүдийг
    # хольж авч чаддаг, хэт тохироход (overfit) тэсвэртэй, шугаман бус
    # хамаарлыг барьж чаддаг тул зээлийн оноо шиг олон хүчин зүйлээс
    # хамаарсан үзүүлэлтэд тохиромжтой.
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Аль шинж загварт хамгийн их нөлөөтэйг эрэмбэлж хадгална
    # (веб хуудсан дээр "юу оноонд хамгийн их нөлөөтэй вэ" гэдгийг харуулна)
    importances = sorted(
        zip(feature_columns, model.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )

    bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "education_map": EDUCATION_MAP,
        "job_types": JOB_TYPES,
        "collateral_map": COLLATERAL_MAP,
        "metrics": {
            "mae": float(mae),
            "r2": float(r2),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
        },
        "clean_stats": clean_stats,
        "feature_importances": importances,
        "score_min": int(y.min()),
        "score_max": int(y.max()),
    }
    joblib.dump(bundle, MODEL_PATH)

    print("=== Өгөгдөл цэвэрлэлтийн статистик ===")
    for key, value in clean_stats.items():
        print(f"  {key}: {value}")
    print()
    print("=== Загварын үнэлгээ (тест дата дээр) ===")
    print(f"  MAE (дунджаар хэдэн оноогоор андуурч байна): {mae:.1f} оноо")
    print(f"  R^2 (оноог хэр сайн тайлбарлаж чадаж байна): {r2:.3f}")
    print()
    print(f"Загварыг '{MODEL_PATH}' файлд хадгаллаа.")


if __name__ == "__main__":
    main()
