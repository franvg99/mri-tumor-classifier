[⬅ Volver al README](../README.md)

# Documentación no técnica

> Este documento explica el proyecto sin dar por sentado conocimiento de programación ni
> de machine learning. Si buscás el detalle técnico (arquitectura, código, infraestructura),
> ver [`documentacion_tecnica.md`](documentacion_tecnica.md).

## Qué es este proyecto

Es mi trabajo final de la Tecnicatura Superior en Ciencias de Datos. Construyo un
**clasificador automático de imágenes de resonancia magnética (MRI) cerebral**. Dada una
imagen de un corte del cerebro, el sistema intenta decir a cuál de estas 4 categorías
pertenece:

- **Glioma**
- **Meningioma**
- **Tumor pituitario**
- **Sin tumor**

## Qué no es este proyecto

**No es una herramienta de diagnóstico clínico.** Es un proyecto académico, que entreno y
evalúo sobre un dataset público de investigación, sin validación regulatoria ni revisión
por profesionales de la salud sobre su desempeño real. No lo pienso como un reemplazo ni
una asistencia al criterio de un radiólogo o médico en la práctica. Mi objetivo es
demostrar un proceso completo de trabajo con datos e inteligencia artificial, de
principio a fin.

## Cómo funciona el modelo, explicado sin tecnicismos

El sistema no "razona" como lo haría un profesional de la salud. Es un modelo estadístico
que entreno para que reconozca patrones visuales asociados a cada categoría después de
analizar miles de ejemplos ya etiquetados (7.200 imágenes, 1.800 de cada clase). En vez
de entrenarlo por completo desde cero, reutilizo una red que ya sabe reconocer formas y
texturas en imágenes en general (entrenada previamente sobre millones de fotografías), y
solo le enseño la parte final: traducir esos patrones visuales a una de las 4 categorías
de este proyecto. Esta técnica se conoce como *transfer learning* y la elijo porque es
habitual en proyectos con recursos de cómputo limitados como este.

## Por qué la métrica prioritaria no es la cantidad total de aciertos

En un contexto sanitario, no todos los errores tienen el mismo costo. Si el modelo indica
"sin tumor" cuando en realidad había un tumor (**falso negativo**), la consecuencia es
mucho más grave que si indica "hay un tumor" cuando no lo había (**falso positivo**, que
en la práctica se traduce en un estudio adicional, no en un daño). Por eso no optimizo la
"exactitud" (accuracy, el porcentaje total de aciertos), sino el **recall o
sensibilidad**: la capacidad de no dejar pasar casos positivos. Un modelo puede tener
accuracy alta y aun así fallar sistemáticamente en la clase que menos margen de error
admite — el recall es la métrica que expone esa falla.

## Limitaciones conocidas hasta ahora

Las tres primeras surgieron del análisis exploratorio de los datos (EDA),
antes de entrenar el modelo; las últimas, de evaluarlo:

- **El dataset combina 3 fuentes distintas de imágenes**, y la clase "Sin tumor" viene
  enteramente de una fuente diferente a las tres clases con tumor. Detecté diferencias
  sistemáticas de brillo y contraste entre clases que coinciden con esa mezcla de
  fuentes — existe el riesgo de que el modelo aprenda a reconocer "de qué máquina/fuente
  vino la imagen" en vez de reconocer la patología real. Tomo medidas para mitigarlo
  (variar artificialmente el brillo/contraste durante el entrenamiento), pero es una
  limitación estructural del dataset que no puedo eliminar del todo. Lo medí: un
  programa muy simple que solo mira el brillo y el contraste de cada imagen, sin ver
  ningún tumor, acierta la clase en el 63% de los casos (al azar acertaría el 25%). Después de entrenar
  el modelo, lo puse a prueba modificando el brillo de las imágenes: el brillo no es la
  señal principal que utiliza, aunque existe una sensibilidad leve.
- **Las imágenes con tumor y las sin tumor parecen provenir de secuencias de resonancia
  distintas.** Las imágenes con tumor se ven casi todas como T1 con contraste, mientras
  que las "sin tumor" mezclan T1, T2 y FLAIR. Lo identifiqué a simple vista y me
  interesa especialmente que lo confirme un profesional médico. Si se confirma, el
  modelo podría aprender a asociar "aspecto de T2" con "sin tumor", y ante una T2 con
  tumor respondería "sin tumor", que es justamente el error más grave. Por eso limito el
  uso del modelo a imágenes T1 con contraste. Medir si el modelo cae en este atajo requiere
  clasificar a mano una muestra de imágenes por secuencia. Preparé esa muestra para un
  profesional, pero no llegué a tener la respuesta antes de la entrega.
- **Las imágenes no vienen etiquetadas con el tipo de corte** (axial, sagital o coronal),
  y el dataset mezcla los tres sin indicarlo.
- **Confunde gliomas con meningiomas.** El 12% de los gliomas se clasifica como
  meningioma. En esos casos el modelo detecta un tumor, pero informa mal de qué tipo es.
- **El dataset contiene muchas imágenes repetidas.** De unas 1.680 imágenes "sin tumor",
  solo alrededor de 860 son realmente distintas. La evaluación corregida las excluye, pero el
  modelo se entrenó con ellas.
- **El error más grave se concentra en un tipo de imagen.** Casi todas las imágenes con tumor
  del dataset son grandes, y ninguna imagen sana tiene ese mismo tamaño, porque provienen de
  fuentes distintas. En los pocos tumores con imágenes chicas, similares a las de las personas
  sanas, el modelo respondió "sin tumor" en 10 de 23 casos. Es una señal de que en parte
  reconoce el origen de la imagen y no solo la enfermedad.
- **Una probabilidad alta no garantiza una respuesta correcta.** Hay casos en los que el
  modelo se equivoca con mucha seguridad aparente.

## Resultados obtenidos

Evalué el modelo con 1.146 imágenes que no utilicé para entrenarlo y que no tienen una copia
casi idéntica entre las de entrenamiento:

| De cada 100 imágenes de... | El modelo reconoce correctamente |
|---|---|
| Glioma | 87 |
| Meningioma | 91 |
| Tumor pituitario | 95 |
| Sin tumor | 97 |

El promedio de las cuatro categorías es **92,5%**. El error más grave, indicar "sin tumor"
cuando había uno, ocurrió en **13 de 1.031 imágenes con tumor (1,3%)**; 9 de esas 13 son
meningiomas.

**Una corrección importante.** La primera evaluación había dado 93,0%. Después descubrí que
257 imágenes de prueba tenían una copia casi idéntica entre las de entrenamiento: la misma
resonancia, guardada con otro contraste o nitidez. Es como si en un examen aparecieran
ejercicios que ya estaban en la guía de estudio: acertarlos no demuestra haber aprendido.
Las excluí y volví a calcular. El reconocimiento de los tumores casi no cambió; el de "sin
tumor" bajó de 99 a 97 de cada 100.

Estos valores corresponden a imágenes del mismo dataset público. No indican cómo se
comportaría el modelo con imágenes de un hospital: en las imágenes con tumor más parecidas
a las de personas sanas, el error grave fue mucho más frecuente (ver Limitaciones).

## Cómo se publicó en la nube

Hasta ese momento el modelo solo funcionaba en mi computadora. Para demostrar que puede
ofrecerse como servicio, lo publiqué en AWS, la plataforma de Amazon que permite alquilar
computadoras por tiempo:

1. Guardé el modelo en un espacio de almacenamiento privado.
2. Creé un permiso limitado, para que el servicio que lo ejecuta solo pueda leer ese
   archivo.
3. Encendí una computadora en la nube que recibe una imagen y responde la categoría más
   probable, junto con la probabilidad de cada una.
4. Envié 40 imágenes de prueba: las 40 respuestas coincidieron con las de mi computadora.
5. La apagué al terminar, porque se cobra por hora aunque nadie la utilice. Estuvo
   encendida 8 minutos, con un costo estimado de 3 centavos de dólar.

Esta es una respuesta real del servicio. La imagen era un glioma y el modelo respondió
"glioma", con una probabilidad de 98,9%:

![Respuesta real del servicio](evidencias_aws/10_prediccion_real.png)

## Estado actual del proyecto

Ya terminé el análisis exploratorio de datos (EDA), elegí la tecnología y el modelo base
(PyTorch y EfficientNet-B0), y preparé los datos: eliminé las imágenes repetidas, separé
las imágenes en grupos de entrenamiento, validación y prueba, y definí las variaciones
artificiales que se aplican durante el entrenamiento. Después entrené el modelo, lo
evalué y lo publiqué en la nube. El proyecto quedó terminado el 9/12/2026. Quedaron para
más adelante dos mejoras: que un profesional médico revise una muestra de imágenes para
identificar el tipo de secuencia de resonancia, y volver a entrenar el modelo separando las
imágenes repetidas antes de dividirlas en grupos. Ver
[`model_card.md`](model_card.md) para el detalle técnico-formal del modelo.

---

**Ver también:** [documentación técnica](documentacion_tecnica.md) ·
[model card](model_card.md) · [arquitectura en AWS](architecture.md) ·
[desarrollo asistido por IA](desarrollo_asistido_por_ia.md)
