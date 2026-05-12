
#################################################################################################
####  ACTIVIDAD 3. APLICACIÓN DE TÉCNICAS DE APRENDIZAJE SUPERVISADO SOBRE DATOS BIOLÓGICOS  ####
#################################################################################################


#### 1. PREPARACIÓN DEL ENTORNO ####

## Primero limpiamos el entorno y definimos el directorio de trabajo
rm(list = ls())
setwd("directorio")

## Cargamos las librerías básicas que necesitaremos
library(caret)           # Entrenamiento de modelos y métricas
library(tidyverse)       # Manipulación de datos
library(pROC)            # Curvas ROC y AUC
library(randomForest)    # Modelos de Random Forest

## Establecemos una semilla para la reproducibilidad
set.seed(123)

## Cargamos los datos
data <- read.csv("data.csv", header = TRUE, sep = ",")

## Comprobamos la estructura y estadísticos de los datos
str(data)
summary(data)
head(data)

# El dataset contiene variables numéricas y categóricas.
# Diagnosis será la variable de clasificación (B vs M) y area3 la variable de regresión (área del tumor).



#### 2. PREPARACIÓN DE LOS DATOS ####

## Eliminamos la variable ID porque es un identificador y no aporta información predictiva
data <- data %>% 
  select(-ID)

## Comprobamos si existen valores perdidos (NA) en el dataset
any(is.na(data))        # Devuelve TRUE si hay algún NA
colSums(is.na(data))    # Número de NA por variable

## Como en este dataset no hay valores NA, no es necesario realizar imputación



# 2.1. PREPARACIÓN DEL DATASET DE CLASIFICACIÓN #

## Convertimos la variable Diagnosis en factor ya que es un problema de clasificación
data$Diagnosis <- factor(data$Diagnosis)

## Creamos el dataset de clasificación
data_class <- data

## Dividimos el dataset en entrenamiento (80%) y test (20%) manteniendo la proporción de clases
index_class <- createDataPartition(data_class$Diagnosis, p = 0.8, list = FALSE)

trainData_class <- data_class[index_class, ]
testData_class  <- data_class[-index_class, ]



# 2.2. PREPARACIÓN DEL DATASET DE REGRESIÓN #

## Creamos el dataset de regresión usando como variable respuesta: area3 (para predecir el área del tumor)

## Eliminamos Diagnosis para evitar introducir información de clasificación
data_reg <- data %>% 
  select(-Diagnosis)

## Dividimos el dataset en entrenamiento (80%) y test (20%)
index_reg <- createDataPartition(data_reg$area3, p = 0.8, list = FALSE)

trainData_reg <- data_reg[index_reg, ]
testData_reg  <- data_reg[-index_reg, ]



#### 3. MODELOS DE CLASIFICACIÓN ####

# 3.1. DEFINICIÓN DEL CONTROL DE ENTRENAMIENTO #

## Usamos validación cruzada 10-fold para evitar sobreajuste
control_class <- trainControl(
  method = "cv",
  number = 10,
  classProbs = TRUE,                  # necesario para calcular la curva ROC
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)



# 3.2. MODELO DE CLASIFICACIÓN: k-NEAREST NEIGHBORS (k-NN) #
# Este modelo clasifica observaciones según la proximidad a sus vecinos

set.seed(123)

## Entrenamiento del modelo k-NN
model_knn <- train(
  Diagnosis ~ .,
  data = trainData_class,
  method = "knn",
  trControl = control_class,
  preProcess = c("center", "scale"),   # se realiza el centrado y escalado de los datos
  metric = "ROC",
  tuneLength = 10                      # Prueba varios k
)

## Resultados del entrenamiento
model_knn


# Evaluación del modelo k-NN en el conjunto de test

## Predicción de clases
pred_knn <- predict(model_knn, newdata = testData_class)

## Predicción de probabilidades
prob_knn <- predict(model_knn, newdata = testData_class, type = "prob")

## Matriz de confusión
confusionMatrix(pred_knn, testData_class$Diagnosis)

## Curva ROC y AUC
roc_knn <- roc(
  response = testData_class$Diagnosis,
  predictor = prob_knn$M
)

plot(roc_knn, main = "Curva ROC - k-NN")
auc(roc_knn)

# Interpretación k-NN:
# - Accuracy ≈ 92-93% indica que el modelo clasifica correctamente la mayoría de los casos.
# - Sensibilidad ≈ 90%: la mayoría de tumores benignos (B) se identifican correctamente.
# - Especificidad 100%: todos los tumores malignos (M) se identifican correctamente.
# - AUC ≈ 0.94 → excelente discriminación global entre B y M.
# Conclusión: k-NN funciona muy bien en este dataset y es equilibrado para ambas clases.



# 3.3. MODELO DE CLASIFICACIÓN: REGRESIÓN LOGÍSTICA #
# Este modelo estima probabilidades de que un tumor sea benigno o maligno

## Entrenamiento del modelo de regresión logística
set.seed(123)

model_logistic <- train(
  Diagnosis ~ .,
  data = trainData_class,
  method = "glm",
  family = binomial,
  trControl = control_class,
  preProcess = c("center", "scale"),
  metric = "ROC"
)

## Resultados del entrenamiento
model_logistic


# Evaluación del modelo de regresión logística en el conjunto de test

## Predicción de clases
pred_logistic <- predict(model_logistic, newdata = testData_class)

## Predicción de probabilidades
prob_logistic <- predict(model_logistic, newdata = testData_class, type = "prob")

## Matriz de confusión
confusionMatrix(pred_logistic, testData_class$Diagnosis)

## Curva ROC y AUC
roc_logistic <- roc(
  response = testData_class$Diagnosis,
  predictor = prob_logistic$M
)

plot(roc_logistic, main = "Curva ROC - Regresión Logística")
auc(roc_logistic)


# Interpretación regresión logística:
# - Accuracy ≈ 94%, muy similar a k-NN.
# - Sensibilidad ≈ 90%, especificidad 100%.
# - AUC ≈ 0.94 indica muy buena discriminación.
# Conclusión: la regresión logística es interpretable y tan eficaz como k-NN en este dataset.




#### 4. MODELOS DE REGRESIÓN PARA PREDICCIÓN DEL ÁREA DEL TUMOR (area3) ####

# Selección de variables 

## Vamos a predecir "area3" usando todas las demás variables numéricas (sin Diagnosis)
regression_vars <- data %>%
  select(-Diagnosis, -area3)  # eliminamos Diagnosis, que no sirve como predictores

## Definimos la variable respuesta
y <- data$area3

## Creamos dataset final para regresión
reg_data <- cbind(y, regression_vars)
colnames(reg_data)[1] <- "area3"


# Partición de datos
set.seed(123)
trainIndex_reg <- createDataPartition(reg_data$area3, p = 0.7, list = FALSE)
trainData_reg <- reg_data[trainIndex_reg, ]
testData_reg  <- reg_data[-trainIndex_reg, ]


# Control de entrenamiento (validación cruzada)
fitControl_reg <- trainControl(
  method = "cv",       # cross-validation
  number = 5           # 5-fold
)


# 4.1. MODELO DE REGRESIÓN: REGRESIÓN LINEAL MÚLTIPLE #
set.seed(123)
lm_model <- train(
  area3 ~ ., 
  data = trainData_reg, 
  method = "lm", 
  trControl = fitControl_reg
)

# Evaluación en entrenamiento (cross-validation)
print(lm_model)

# Predicción sobre el conjunto de test
pred_lm <- predict(lm_model, newdata = testData_reg)

# Métricas de regresión
lm_rmse <- sqrt(mean((pred_lm - testData_reg$area3)^2))
lm_r2   <- cor(pred_lm, testData_reg$area3)^2

cat("Regresión lineal:\n")
cat("RMSE:", lm_rmse, "\n")
cat("R²:", lm_r2, "\n\n")

# Interpretación:
# - Un RMSE bajo indica predicciones cercanas a los valores reales.
# - Un R² ≈ 0.90 indica que el modelo explica gran parte de la variabilidad del área del tumor.



# 4.2. MODELO DE REGRESIÓN: RANDOM FOREST #
set.seed(123)
rf_model <- train(
  area3 ~ ., 
  data = trainData_reg, 
  method = "rf", 
  trControl = fitControl_reg,
  tuneLength = 5       # prueba 5 valores de mtry
)

# Evaluación del modelo Random Forest
print(rf_model)

# Predicción sobre test
pred_rf <- predict(rf_model, newdata = testData_reg)

# Métricas de regresión
rf_rmse <- sqrt(mean((pred_rf - testData_reg$area3)^2))
rf_r2   <- cor(pred_rf, testData_reg$area3)^2

cat("Random Forest (regresión):\n")
cat("RMSE:", rf_rmse, "\n")
cat("R²:", rf_r2, "\n\n")

# Interpretación:
# - Random Forest captura relaciones no lineales.
# - RMSE menor y R² mayor que regresión lineal indica mejor desempeño en este dataset.



# 4.3. COMPARACIÓN DE MODELOS #
cat("Comparación final:\n")
cat("RMSE - Lineal:", lm_rmse, "| RF:", rf_rmse, "\n")
cat("R²   - Lineal:", lm_r2, "| RF:", rf_r2, "\n")


# Interpretación comparación modelos de regresión:
# - Random Forest es el modelo más preciso para predecir área del tumor.
# - La regresión lineal ofrece interpretación más sencilla pero menor precisión.

