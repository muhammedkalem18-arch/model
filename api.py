import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from huggingface_hub import hf_hub_download

REPO_ID = "muhammedkalem18/karlilik_tahmini"

paket = joblib.load(hf_hub_download(repo_id=REPO_ID, filename="rf_model.joblib"))
model = paket["model"]
sutunlar = paket["sutunlar"]

app = FastAPI(title="Nova Yüksek Kâr Tahmini")


@app.get("/")
def durum():
    return {"durum": "çalışıyor", "girdiler": sutunlar}


@app.post("/tahmin")
def tahmin(girdi: dict):
    eksik = [s for s in sutunlar if s not in girdi]
    if eksik:
        raise HTTPException(status_code=422, detail=f"Eksik alanlar: {eksik}")

    try:
        X = pd.DataFrame([girdi])[sutunlar]
        sonuc = int(model.predict(X)[0])
        olasilik = model.predict_proba(X)[0][list(model.classes_).index(1)]
    except (ValueError, TypeError) as hata:
        raise HTTPException(status_code=422, detail=f"Geçersiz girdi: {hata}")

    return {"yuksek_karli": sonuc, "olasilik": float(olasilik)}

@app.get("/bilgi")
def bilgi():
    import json

    rapor = paket.get("rapor")
    if rapor is not None:
        rapor = json.loads(pd.DataFrame(rapor).to_json())

    onem = {}
    try:
        adlar = model.named_steps["prep"].get_feature_names_out()
        degerler = model.named_steps["clf"].feature_importances_
        onem = {str(a): float(d) for a, d in zip(adlar, degerler)}
    except (AttributeError, KeyError):
        pass

    return {
        "sutunlar": list(sutunlar),
        "dogruluk": float(paket.get("dogruluk") or 0),
        "rapor": rapor,
        "onem": onem,
    }
