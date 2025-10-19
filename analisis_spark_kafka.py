from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, trim, regexp_replace, when, isnan, count, lit
from pyspark.sql.functions import udf
from pyspark.sql.types import DoubleType
import os

# Crear sesión Spark
spark = SparkSession.builder \
    .appName("AnalisisCOVID_Spark") \
    .master("local[*]") \
    .getOrCreate()

# Rutas
INPUT_CSV = "covid_data.csv"
OUT_DIR = "/home/vboxuser/Fase3/resultados"
os.makedirs(OUT_DIR, exist_ok=True)

print("=== Iniciando análisis con Spark ===")

# 1) LECTURA
df = spark.read.option("header", True).csv(INPUT_CSV, inferSchema=True)
print(f"Registros totales (raw): {df.count():,}")

# 2) LIMPIEZA Y NORMALIZACIÓN
cols_interes = ["Nombre departamento", "Nombre municipio", "Sexo", "Edad", "Unidad de medida de edad", "Estado", "Fecha de muerte", "Recuperado"]
df = df.select([c for c in cols_interes if c in df.columns])

# Normalización de texto
for c in ["Nombre departamento", "Nombre municipio", "Sexo", "Estado", "Recuperado"]:
    df = df.withColumn(c, lower(trim(regexp_replace(col(c), "[ÁÉÍÓÚáéíóúÑñ]", "aeioun"))))

# Edad numérica
df = df.withColumn("Edad", col("Edad").cast("int"))

# Conversión de edad a años
df = df.withColumn(
    "Edad_years",
    when(col("Unidad de medida de edad").contains("mes"), col("Edad") / 12)
    .when(col("Unidad de medida de edad").contains("dia"), col("Edad") / 365)
    .otherwise(col("Edad"))
)

# Definir outcome
df = df.withColumn(
    "outcome",
    when((col("Fecha de muerte").isNotNull()) | (col("Estado").contains("falle")), "fallecido")
    .when(col("Recuperado").contains("recup"), "Recuperado")
    .otherwise("otro")
)

# Eliminar registros sin datos esenciales
df_clean = df.na.drop(subset=["Nombre departamento", "Nombre municipio", "Sexo"])
print(f"Registros tras limpieza: {df_clean.count():,}")

# 3) ANÁLISIS

# Top 5 municipios con más casos
top5_municipios = df_clean.groupBy("Nombre municipio").count().orderBy(col("count").desc()).limit(5)
print("\nTop 5 municipios con más casos:")
top5_municipios.show()

# Casos en Boyacá
boyaca = df_clean.filter(col("Nombre departamento").contains("boyaca"))
total_boyaca = boyaca.count()
print(f"\nTotal casos en Boyacá: {total_boyaca:,}")

# Top 5 municipios en Boyacá
top5_boyaca = boyaca.groupBy("Nombre municipio").count().orderBy(col("count").desc()).limit(5)
print("\nTop 5 municipios en Boyacá:")
top5_boyaca.show()

# Distribución por Sexo en Boyacá
sexo_boyaca = boyaca.groupBy("Sexo").count()
print("\nDistribución por Sexo en Boyacá:")
sexo_boyaca.show()

# Tasa de fallecimiento por departamento
from pyspark.sql import functions as F

tasa_fallecimiento = (
    df_clean.groupBy("Nombre departamento")
    .agg(
        (F.sum(when(col("outcome") == "fallecido", 1).otherwise(0)) / F.count("*")).alias("tasa_fallecimiento")
    )
    .orderBy(col("tasa_fallecimiento").desc())
)
print("\nTasa de fallecimiento por departamento:")
tasa_fallecimiento.show(10, truncate=False)

# 4) GUARDAR RESULTADOS LOCALMENTE (NO EN HDFS)
df_clean.write.mode("overwrite").option("header", True).csv(f"file://{OUT_DIR}/df_clean")
top5_municipios.write.mode("overwrite").option("header", True).csv(f"file://{OUT_DIR}/top5_municipios")
tasa_fallecimiento.write.mode("overwrite").option("header", True).csv(f"file://{OUT_DIR}/tasa_fallecimiento")

print("\n Análisis finalizado. Resultados guardados en:", OUT_DIR)

spark.stop()
