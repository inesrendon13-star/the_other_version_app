from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__, static_folder='static', static_url_path='/static')

# ================== CONFIG ==================
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# === Catálogos / opciones para variables (para el formulario dinámico) ===
VARIABLE_DEFS = {
    # EDAD ahora como slider (range) con límites 18–80, neutro en el CSS
    "EDAD": {
        "label": "Edad",
        "type": "range",
        "placeholder": "Ej. 30",
        "inputmode": "decimal",
        "min": 18,
        "max": 80,
        "step": 1,
    },

    "DOMINIO": {
        "label": "Población rural y urbana",
        "type": "select",
        "choices": { 0: "Rural", 1: "Urbana" },
        "hint": "0 Rural, 1 Urbana",
    },

    "TLOC": {
        "label": "Tamaño de localidad",
        "type": "select",
        "choices": {
            1: "100,000 y más habitantes",
            2: "15,000 a 99,999 habitantes",
            3: "2,500 a 14,999 habitantes",
            4: "Menor a 2,500 habitantes",
        },
        "hint": "1: ≥100k · 2: 15k–99,999 · 3: 2,500–14,999 · 4: <2,500",
    },

    "ESTRATO": {
        "label": "Estrato",
        "type": "select",
        "choices": { 1: "Bajo", 2: "Medio bajo", 3: "Medio alto", 4: "Alto" },
        "hint": "1 Bajo, 2 Medio bajo, 3 Medio alto, 4 Alto",
    },

    "SEXO": {
        "label": "Sexo",
        "type": "select",
        "choices": { 1: "Hombre", 2: "Mujer" },
        "hint": "1 Hombre, 2 Mujer",
    },

    "NIVEL": {
        "label": "Nivel educativo",
        "type": "select",
        "choices": {
            0:  "00 Ninguno",
            1:  "01 Preescolar o kínder",
            2:  "02 Primaria",
            3:  "03 Secundaria",
            4:  "04 Normal básica",
            5:  "05 Técnico terminal con secundaria",
            6:  "06 Preparatoria o bachillerato",
            7:  "07 Técnico superior (con prepa)",
            8:  "08 Licenciatura o ingeniería",
            9:  "09 Especialidad",
            10: "10 Maestría",
            11: "11 Doctorado",
        },
        "hint": "00 Ninguno … 11 Doctorado",
    },
}

def build_schema(feature_names):
    """Devuelve el schema de campos (lista de dicts) a partir de los nombres de features."""
    if not feature_names:
        return None
    schema = []
    for name in feature_names:
        meta = VARIABLE_DEFS.get(name, {"label": name.title(), "type": "number"})
        schema.append({
            "name": name,
            "label": meta.get("label", name),
            "type": meta.get("type", "number"),
            "placeholder": meta.get("placeholder", ""),
            "inputmode": meta.get("inputmode", "decimal"),
            "choices": meta.get("choices"),
            "hint": meta.get("hint", ""),
            "min": meta.get("min"),
            "max": meta.get("max"),
            "step": meta.get("step", "any"),
        })
    return schema

# Define archivo y FEATURES (en el ORDEN EXACTO del entrenamiento)
MODEL_CONFIG = {
    "CDMX":       { "file": "modelo_exclusion_CDMX.joblib",       "features": ["EDAD", "TLOC", "NIVEL"] },
    "PUEBLA":     { "file": "modelo_exclusion_PUEBLA.joblib",     "features": ["EDAD", "ESTRATO", "NIVEL"] },
    "TAMAULIPAS": { "file": "modelo_exclusion_TAMAULIPAS.joblib", "features": ["EDAD", "NIVEL"] },
    "CHIAPAS":    { "file": "modelo_exclusion_CHIAPAS.joblib",    "features": ["EDAD", "NIVEL"] },
}
# =====================================================

_LOADED_MODELS = {}

def get_model(name: str):
    cfg = MODEL_CONFIG.get(name)
    if not cfg:
        return None, f"Modelo '{name}' no está configurado."
    if name in _LOADED_MODELS:
        return _LOADED_MODELS[name], None
    path = os.path.join(MODELS_DIR, cfg["file"])
    if not os.path.exists(path):
        return None, f"No se encontró el archivo del modelo: {path}"
    try:
        model = joblib.load(path)
        _LOADED_MODELS[name] = model
        return model, None
    except Exception as e:
        return None, f"Error al cargar el modelo '{name}': {e}"

def parse_number(txt: str):
    if txt is None:
        raise ValueError("valor vacío")
    txt = txt.strip().replace(",", ".")
    return float(txt)

def get_feature_importance(model, feature_names):
    """
    Extrae coeficientes (CON SIGNO) de una LR. Funciona si viene en Pipeline.
    Devuelve lista alineada a feature_names (puede truncar/rellenar con 0.0).
    """
    clf = None
    if hasattr(model, "named_steps"):
        if "lr" in model.named_steps and hasattr(model.named_steps["lr"], "coef_"):
            clf = model.named_steps["lr"]
        else:
            for _, step in getattr(model, "steps", []):
                if hasattr(step, "coef_"):
                    clf = step
    if clf is None and hasattr(model, "coef_"):
        clf = model
    if clf is None or not hasattr(clf, "coef_"):
        return None

    coef = getattr(clf, "coef_", None)
    if coef is None:
        return None

    coef = coef[0] if getattr(coef, "ndim", 1) > 1 else coef
    n = min(len(coef), len(feature_names))
    coefs = [float(coef[i]) for i in range(n)]  # <-- SIGNO conservado
    if len(feature_names) > n:
        coefs += [0.0] * (len(feature_names) - n)
    return coefs

# ================== ROUTES ==================
@app.route("/")
def home():
    return render_template("base.html", title="THE OTHER VERSION")

@app.route("/objetivo")
def objetivo():
    return render_template("objetivo.html", title="Objetivo")

@app.route("/insights")
def insights():
    return render_template("insights.html", title="Insights del modelo")

@app.route("/semaforo")
def semaforo():
    return render_template("semaforo.html", title="Semáforo")

# ========= PRUEBA =========
@app.route("/prueba", methods=["GET", "POST"])
def prueba():
    models_list = list(MODEL_CONFIG.keys())
    chosen = (request.values.get("modelo") or "").upper().strip()
    feature_names = MODEL_CONFIG.get(chosen, {}).get("features") if chosen else None
    schema = build_schema(feature_names) if feature_names else None

    result = None
    probs = None
    errors = []
    model_for_imps = None

    user_vals = {}
    if schema:
        for f in schema:
            user_vals[f["name"]] = request.values.get(f["name"], "")

    if request.method == "POST":
        if not chosen:
            errors.append("Selecciona un modelo.")
        elif not schema:
            errors.append(f"El modelo '{chosen}' no está configurado.")

        if not errors:
            model, err = get_model(chosen)
            if err:
                errors.append(err)
            else:
                model_for_imps = model
                x_row = []
                try:
                    for f in schema:
                        raw = request.form.get(f["name"], "")
                        val = parse_number(raw)
                        x_row.append(val)
                except ValueError as ve:
                    errors.append(f"Revisa el valor de '{f['label']}': {ve}")

                if not errors:
                    X = np.array([x_row], dtype=float)
                    try:
                        proba = model.predict_proba(X)[0]
                        probs = {"p0": float(proba[0]), "p1": float(proba[1])}
                        result = probs["p1"]
                    except Exception as e:
                        errors.append(f"Error al ejecutar predict_proba: {e}")

    # ===== Datos para Plotly =====
    importance_data = []
    prob_percent = None
    plot_config = None

    if result is not None:
        prob_percent = float(result) * 100.0
        if schema and model_for_imps:
            f_names = [f["name"] for f in schema]
            f_labels = [f["label"] for f in schema]
            coefs = get_feature_importance(model_for_imps, f_names)
            if coefs:
                rows = [{"label": lbl, "coef": float(c)} for lbl, c in zip(f_labels, coefs)]
                # ordenar por |coef|, pero se envía el SIGNO en "coef"
                rows.sort(key=lambda d: abs(d["coef"]), reverse=True)
                importance_data = rows

        plot_config = { "prob": round(prob_percent, 1), "importance": importance_data }

    return render_template(
        "prueba.html",
        title="Prueba el modelo",
        models=models_list,
        chosen=chosen,
        schema=schema,
        user_vals=user_vals,
        result=result,
        probs=probs,
        errors=errors,
        prob_percent=prob_percent,
        importance_data=importance_data,
        plot_config=plot_config,  # JSON para JS
    )

if __name__ == "__main__":
    app.run(debug=True)