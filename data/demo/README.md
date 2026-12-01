# Instantánea de una ejecución real del pipeline

Copia de `reports/` tras ejecutar, el 1 dic 2026:

```bash
make ollama-up
AI_PROVIDER=ollama python -m airbnb_price run --top-n 20
```

- Entrada: la muestra versionada (`data/sample/`, 2.000 alojamientos; 1.623 con precio válido).
- Modelo: v0.3.0 (`models/`).
- IA: Ollama con `qwen2.5:1.5b`. 20 de 20 alojamientos enriquecidos, 35 llamadas y 0 errores (`run_metrics.json`).

La API la sirve en `GET /market` y `GET /outliers` cuando no hay una ejecución local en
`reports/`. Es lo que ve el despliegue público, donde no se ejecuta el pipeline ni hay un
LLM real. Para regenerarla, repite los comandos y copia `predictions.csv`,
`run_metrics.json` y `report.md` aquí.
