# Informe de ejecución del pipeline

Generado el 2026-12-01T19:01:23+00:00 · modelo `0.3.0` entrenado el 2026-11-23T17:40:46+00:00

## Resumen

| Indicador | Valor |
| --- | --- |
| Alojamientos de entrada | 2000 |
| Alojamientos con precio estimado | 1623 |
| Desviación absoluta media (€) | 28.22 |
| Desviación absoluta mediana (€) | 14.47 |
| MAE del modelo en test (€) | 47.25 |
| R² del modelo en test | 0.6224 |
| Proveedor de IA | ollama (qwen2.5:1.5b, qwen2.5:1.5b) |
| Llamadas / errores de IA | 35 / 0 |
| Filas enriquecidas con IA | 20 de 20 |

## Los 20 alojamientos más desviados

Desviación = precio anunciado − precio estimado. Positiva: anunciado por encima de lo esperable.

| id | Barrio | Precio (€) | Estimado (€) | Desviación (€) | Sentimiento | Explicación |
| --- | --- | --- | --- | --- | --- | --- |
| 811231156254781926 | Bellas Vistas | 1000.00 | 242.09 | 757.91 | — | El precio anunciado de este alojamiento se desvía significativamente del precio estimado por el modelo, con una diferencia de €757.91. Este desvío podría deberse a factores como la ubicación específica del inmueble en r… |
| 27111785 | Universidad | 736.00 | 231.60 | 504.40 | 0.9983 | El precio anunciado del alojamiento se desvía significativamente del estimado por el modelo, con una diferencia de €504.4. Este desvío podría deberse a factores como la ubicación específica del barrio (Universidad) o la… |
| 1597217888662468001 | El Viso | 999.00 | 526.87 | 472.13 | 0.95 | El precio anunciado del alojamiento en El Viso es significativamente más alto que el estimado por el modelo, con una desviación de €472.13. Este diferencia podría deberse a factores como la ubicación estratégica, las ca… |
| 1749226841679117417 | Pinar del Rey | 956.50 | 500.45 | 456.05 | — | El precio anunciado de este alojamiento se desvía significativamente del precio estimado por el modelo, con una diferencia de €456.05. Este desvío podría deberse a factores como la ubicación específica del inmueble en r… |
| 1457416987505765462 | Castillejos | 866.00 | 478.58 | 387.42 | 0.89 | El precio anunciado se desvía significativamente del estimado por el modelo, con una diferencia de €387.42. Este desvío podría deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos, variaci… |
| 1343482930511970694 | Justicia | 736.00 | 354.92 | 381.08 | 0.975 | El precio anunciado es significativamente más alto que el estimado por el modelo, con una desviación de €381.08. Este diferencia podría deberse a factores como la ubicación estratégica del alojamiento en relación con lo… |
| 1353479252123442662 | Palacio | 488.00 | 187.42 | 300.58 | 0.98 | El precio anunciado se desvía significativamente del modelo estimado por un factor de más de dos veces, con una diferencia de €300.58. Esta desviación podría deberse a factores como diferencias en la calidad y cantidad… |
| 1680507445990928073 | Cortes | 614.00 | 319.21 | 294.79 | 0.584 | El precio anunciado se desvía significativamente del estimado por el modelo, con una diferencia de €294.79. Este desvío puede deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos, variacio… |
| 996914711122468534 | Imperial | 629.00 | 365.56 | 263.44 | 0.777 | El precio anunciado es significativamente más alto que el estimado por el modelo, con una desviación de €263.44. Este diferencia podría deberse a factores como la ubicación estratégica del barrio Imperial, donde los pre… |
| 833408019818653808 | Pinar del Rey | 491.67 | 230.02 | 261.65 | 0.785 | El precio anunciado se desvía significativamente del estimado por el modelo, con una diferencia de €261.65. Este desvío puede deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos, variació… |
| 558545068634270664 | Justicia | 395.00 | 136.87 | 258.13 | 0.965 | El precio anunciado se desvía significativamente del estimado por el modelo, con una diferencia de €258.13. Este desajuste podría deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos entre… |
| 573636439018053232 | Almagro | 470.22 | 219.44 | 250.78 | — | El precio anunciado de este alojamiento se desvía significativamente del precio estimado por el modelo, con una diferencia de €250.78. Este desvío podría deberse a factores como la ubicación específica del inmueble en r… |
| 1664788765500075265 | Lucero | 300.00 | 64.49 | 235.51 | 0.705 | El precio anunciado del alojamiento en Lucero es considerablemente más elevado que el estimado por el modelo. La diferencia entre los dos precios es de €235,51, lo cual sugiere un desvío significativo en la información… |
| 44551437 | Justicia | 457.00 | 222.58 | 234.42 | 0.78 | El precio anunciado se desvía significativamente del estimado por el modelo, con una diferencia de €234.42. Este desvío podría deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos, o posib… |
| 1774608335765204854 | Universidad | 460.00 | 228.89 | 231.11 | — | El precio anunciado de este alojamiento se desvía significativamente del precio estimado por el modelo, con una diferencia de €231.11. Este desvío podría deberse a factores como la ubicación específica del inmueble en r… |
| 1212835179747219178 | Trafalgar | 489.35 | 260.26 | 229.09 | 0.975 | El precio anunciado se desvía significativamente del modelo estimado, con una diferencia de €229.09 por noche. Este desvío podría deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos, vari… |
| 29171091 | Universidad | 390.00 | 162.21 | 227.79 | 0.785 | El precio anunciado se desvía significativamente del estimado por el modelo, con una diferencia de €227.79. Este desvío podría deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos entre la… |
| 822943984385715457 | Universidad | 445.67 | 222.72 | 222.95 | 0.965 | El precio anunciado se desvía significativamente del estimado por el modelo, con una diferencia de €222.95. Este desajuste podría deberse a factores como diferencias en la calidad y cantidad de servicios ofrecidos, vari… |
| 1747060215370069486 | Almendrales | 353.00 | 140.77 | 212.23 | — | El precio anunciado de este alojamiento se desvía significativamente del precio estimado por el modelo, con una diferencia de €212.23. Este desvío podría deberse a factores como la ubicación específica del edificio o la… |
| 1233381121692204806 | Aluche | 349.00 | 139.11 | 209.89 | 0.9917 | El precio anunciado del alojamiento se desvía significativamente del estimado por el modelo, con una diferencia de €209.89. Este desvío puede deberse a factores como diferencias en la calidad y cantidad de servicios ofr… |

## Barrios con mayor desviación media (mín. 5 alojamientos, top 5)

| Barrio | Alojamientos | Desviación abs. media (€) |
| --- | --- | --- |
| Bellas Vistas | 15 | 74.92 |
| Castilla | 6 | 69.60 |
| Pinar del Rey | 15 | 67.95 |
| El Viso | 12 | 52.93 |
| Lucero | 6 | 51.03 |

## Duración por etapa (s)

| Etapa | Segundos |
| --- | --- |
| ingesta_s | 0.1 |
| prediccion_s | 0.207 |
| ia_s | 285.59 |
| escritura_s | 0.04 |
| total_s | 285.94 |
