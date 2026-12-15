# Credit scoring API

API que recibe los datos de una solicitud de préstamo y devuelve la probabilidad de impago y una decisión: aprobar o mandar a revisión manual. El modelo se entrena dentro de la imagen de Docker, así que cualquiera puede reproducirlo con dos comandos.

## Datos

German Credit (Statlog, UCI): 1.000 solicitudes de préstamo, el 30 % con impago. Se usa la versión de 9 variables que incluye la librería `dalex`, guardada en `data/german_credit.csv`.

La variable `sex` está en los datos pero **no entra en el modelo**: decidir un crédito por sexo es discriminatorio. Solo se usa para revisar las salidas por grupo.

## Modelo

| Paso | Qué se hace |
| --- | --- |
| Partición | 80 % entrenamiento, 20 % test, estratificada por impago. |
| Preparación | One-hot de las categóricas y escalado de las numéricas dentro de un `Pipeline`, para que no haya fuga de información del test. |
| Comparación | Regresión logística (línea base) frente a Random Forest ajustado con `GridSearchCV`. Validación cruzada estratificada de 5 particiones, métrica ROC AUC. |
| Umbral | Se elige con predicciones *out-of-fold* del entrenamiento (mejor F1 para la clase impago). El test no se toca hasta el final. |
| Evaluación | Una sola vez, sobre el test. |

Resultados (se generan en `model/metrics.json` al entrenar):

| Métrica | Valor |
| --- | --- |
| ROC AUC en validación cruzada: regresión logística | 0,738 |
| ROC AUC en validación cruzada: Random Forest | 0,762 (elegido) |
| Umbral de decisión | 0,468 |
| ROC AUC en test | 0,786 |
| F1 de la clase impago en test | 0,606 |
| Matriz de confusión en test (200 solicitudes) | 47 impagos detectados, 13 no detectados, 48 falsas alarmas |

Revisión por sexo en el test: se manda a revisión al 52,5 % de las mujeres (61) y al 45,3 % de los hombres (139). El impago real es del 32,8 % y del 28,8 %. La diferencia es mayor que la del impago real, aunque el modelo no ve el sexo: otras variables, como la edad, pueden hacer de sustituto. Con 61 mujeres en el test no se puede concluir nada firme, pero en un sistema real habría que analizarlo.

## Cómo ejecutarlo

Hace falta Docker.

```bash
docker build -t credit-scoring-api .
docker run --rm -p 8000:8000 credit-scoring-api
```

Después, abre http://localhost:8000/docs para probar la API desde el navegador.

Ejemplo de llamada:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"job": 2, "housing": "own", "saving_accounts": "little", "checking_account": "moderate", "credit_amount": 5951, "duration": 48, "purpose": "radio/TV", "age": 22}'
```

Respuesta:

```json
{"default_probability": 0.6468, "decision": "review", "threshold": 0.468, "model": "random_forest"}
```

## Tests

```bash
pip install -r requirements-dev.txt
python train.py
python -m pytest
```

Los tests comprueban que la API responde, que la decisión sigue al umbral, que rechaza valores desconocidos o campos que faltan, y que mandar el sexo no cambia la predicción.

## Estructura

```
data/german_credit.csv   datos
train.py                 entrenamiento, umbral y métricas
app/main.py              API (FastAPI)
tests/test_api.py        tests de la API
Dockerfile               imagen que entrena el modelo y arranca la API
```
