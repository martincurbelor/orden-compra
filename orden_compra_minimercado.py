"""
Orden de Compra Semanal — Minimercado Axion
============================================
Fuente:    ventas_axion.ventas_diarias
Algoritmo: Prophet (Meta) con estacionalidad anual + feriados Uruguay
Output:    Excel con cantidad a pedir por producto para la próxima semana

Requisitos:
    pip install mysql-connector-python pandas prophet openpyxl holidays numpy

Configuración: editar sección CONFIG.
"""

import mysql.connector
import pandas as pd
import numpy as np
from prophet import Prophet
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import holidays
import warnings
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", 3306)),
    "user":     os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME", "ventas_axion"),
}

CATEGORIAS_EXCLUIR = ["COMBUSTIBLE"]
SEMANAS_HISTORIA   = 104   # 2 años
MIN_SEMANAS_MODELO = 12    # mínimo para que Prophet sea confiable
OUTPUT_PATH = r"C:\Users\marti\OneDrive\Documentos\Otros\Infocus\Axion\_Forecast\orden_compra.xlsx"


# ─────────────────────────────────────────────
# 1. EXTRACCIÓN
# ─────────────────────────────────────────────
def extraer_ventas():
    print("Conectando a ventas_axion...")
    conn = mysql.connector.connect(**DB_CONFIG)

    fecha_inicio = (datetime.now() - timedelta(weeks=SEMANAS_HISTORIA)).strftime("%Y-%m-%d")
    excluir = ", ".join([f"'{c}'" for c in CATEGORIAS_EXCLUIR])

    query = f"""
        SELECT
            DATE(fecha)      AS fecha,
            producto,
            categoria,
            SUM(cantidad)    AS unidades
        FROM ventas_diarias
        WHERE fecha          >= '{fecha_inicio}'
          AND cantidad        > 0
          AND categoria NOT IN ({excluir})
        GROUP BY DATE(fecha), producto, categoria
        ORDER BY fecha, producto
    """

    print("Leyendo historial...")
    df = pd.read_sql(query, conn)
    conn.close()
    df["fecha"] = pd.to_datetime(df["fecha"])

    print(f"  {len(df):,} registros | {df['producto'].nunique()} productos")
    print(f"  Período: {df['fecha'].min().date()} → {df['fecha'].max().date()}")
    return df


# ─────────────────────────────────────────────
# 2. FERIADOS URUGUAY para Prophet
# ─────────────────────────────────────────────
def construir_feriados():
    registros = []
    for año in range(datetime.now().year - 2, datetime.now().year + 2):
        uy = holidays.Uruguay(years=año)
        for fecha, nombre in uy.items():
            registros.append({
                "holiday":          nombre,
                "ds":               pd.Timestamp(fecha),
                "lower_window":     0,
                "upper_window":     1,   # efecto se extiende al día siguiente
            })
    return pd.DataFrame(registros)


def proxima_semana():
    hoy         = datetime.now().date()
    lunes       = hoy + timedelta(days=(7 - hoy.weekday()))
    domingo     = lunes + timedelta(days=6)
    uy          = holidays.Uruguay(years=[lunes.year, domingo.year])
    feriados    = [f for f in uy.keys() if lunes <= f <= domingo]
    return {
        "lunes":          lunes,
        "domingo":        domingo,
        "tiene_feriado":  len(feriados) > 0,
        "nombres":        [uy[f] for f in feriados],
    }


# ─────────────────────────────────────────────
# 3. MODELO PROPHET POR PRODUCTO
# ─────────────────────────────────────────────
def predecir(serie_diaria, feriados_df):
    """
    Recibe serie diaria de un producto.
    Agrega a semanas, ajusta Prophet, devuelve predicción para próxima semana.
    """
    serie_semanal = (
        serie_diaria
        .set_index("fecha")["unidades"]
        .resample("W-MON")           # semanas que empiezan el lunes
        .sum()
        .reset_index()
        .rename(columns={"fecha": "ds", "unidades": "y"})
    )

    if len(serie_semanal) < MIN_SEMANAS_MODELO:
        return None

    m = Prophet(
        yearly_seasonality  = True,
        weekly_seasonality  = False,   # datos semanales, no diarios
        daily_seasonality   = False,
        holidays            = feriados_df,
        interval_width      = 0.80,
        changepoint_prior_scale = 0.05,
    )
    m.fit(serie_semanal)

    futuro   = m.make_future_dataframe(periods=1, freq="W-MON")
    forecast = m.predict(futuro)
    pred     = forecast.iloc[-1]

    # Promedios para referencia
    prom_4s  = round(serie_semanal["y"].tail(4).mean(), 1)
    prom_12s = round(serie_semanal["y"].tail(12).mean(), 1)

    return {
        "pedir":       max(1, round(pred["yhat"])),        # predicción central
        "pred_lower":  max(0, round(pred["yhat_lower"], 1)),
        "pred_upper":  max(0, round(pred["yhat_upper"], 1)),
        "prom_4s":     prom_4s,
        "prom_12s":    prom_12s,
        "semanas":     len(serie_semanal),
        "semana_ds":   pred["ds"].strftime("%d/%m/%Y"),
    }


# ─────────────────────────────────────────────
# 4. GENERAR ORDEN
# ─────────────────────────────────────────────
def generar_orden(df_ventas, feriados_df):
    productos = df_ventas["producto"].unique()
    print(f"\nModelando {len(productos)} productos con Prophet...")

    resultados = []
    sin_datos  = 0

    for i, prod in enumerate(productos):
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(productos)}...")

        serie     = df_ventas[df_ventas["producto"] == prod].copy()
        categoria = serie["categoria"].iloc[0]
        pred      = predecir(serie, feriados_df)

        if pred is None:
            sin_datos += 1
            continue

        resultados.append({
            "Producto":       prod,
            "Categoría":      categoria,
            "Semana":         pred["semana_ds"],
            "Predicción":     pred["pedir"],
            "Mín esperado":   pred["pred_lower"],
            "Máx esperado":   pred["pred_upper"],
            "Prom 4 sem":     pred["prom_4s"],
            "Prom 12 sem":    pred["prom_12s"],
            "Sem. historia":  pred["semanas"],
            "PEDIR":          pred["pedir"],
        })

    print(f"  {len(resultados)} productos modelados | {sin_datos} sin historia suficiente")
    return (pd.DataFrame(resultados)
            .sort_values(["Categoría", "Predicción"], ascending=[True, False])
            .reset_index(drop=True))


# ─────────────────────────────────────────────
# 5. EXPORTAR EXCEL
# ─────────────────────────────────────────────
def exportar_excel(df, semana):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Orden de Compra"

    ROJO   = "C0392B"
    OSCURO = "2C3E50"
    GRIS   = "F2F2F2"
    VERDE  = "E8F5E9"
    BLANCO = "FFFFFF"

    thin  = Side(style="thin", color="DDDDDD")
    borde = Border(left=thin, right=thin, top=thin, bottom=thin)
    ncols = len(df.columns)

    # Título
    ws.merge_cells(f"A1:{get_column_letter(ncols)}1")
    c           = ws["A1"]
    c.value     = "ORDEN DE COMPRA SEMANAL — MINIMERCADO AXION"
    c.font      = Font(name="Arial", bold=True, size=13, color=BLANCO)
    c.fill      = PatternFill("solid", fgColor=ROJO)
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28

    feriado_txt = ("⚠ Feriado: " + ", ".join(semana["nombres"])
                   if semana["tiene_feriado"] else "Sin feriados")
    ws.merge_cells(f"A2:{get_column_letter(ncols)}2")
    c           = ws["A2"]
    c.value     = (f"Generado: {datetime.now().strftime('%d/%m/%Y %H:%M')}  |  "
                   f"Semana: {semana['lunes'].strftime('%d/%m')} — "
                   f"{semana['domingo'].strftime('%d/%m/%Y')}  |  "
                   f"{feriado_txt}  |  Productos: {len(df)}")
    c.font      = Font(name="Arial", size=10,
                       color="B7410E" if semana["tiene_feriado"] else "666666")
    c.alignment = Alignment(horizontal="center")
    ws.row_dimensions[2].height = 16

    ws.append([])

    # Headers
    ws.append(list(df.columns))
    hr = ws.max_row
    for col, h in enumerate(df.columns, 1):
        c           = ws.cell(row=hr, column=col)
        c.fill      = PatternFill("solid", fgColor=OSCURO)
        c.font      = Font(name="Arial", bold=True, color=BLANCO, size=10)
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.row_dimensions[hr].height = 32

    # Datos
    for ri, row in enumerate(df.itertuples(index=False), hr + 1):
        fc = GRIS if ri % 2 == 0 else BLANCO
        for ci, val in enumerate(row, 1):
            c           = ws.cell(row=ri, column=ci, value=val)
            c.font      = Font(name="Arial", size=10)
            c.border    = borde
            c.alignment = Alignment(horizontal="left" if ci <= 2 else "center")
            c.fill      = PatternFill("solid", fgColor=fc)

        # Columna PEDIR en verde destacada
        c      = ws.cell(row=ri, column=ncols)
        c.fill = PatternFill("solid", fgColor=VERDE)
        c.font = Font(name="Arial", bold=True, size=11, color="1B5E20")

    # Anchos
    anchos = [32, 18, 13, 11, 12, 12, 10, 11, 13, 10]
    for i, a in enumerate(anchos[:ncols], 1):
        ws.column_dimensions[get_column_letter(i)].width = a

    ws.freeze_panes = "A5"

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    wb.save(OUTPUT_PATH)
    print(f"\n✓ Excel guardado en:\n  {OUTPUT_PATH}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  ORDEN DE COMPRA — MINIMERCADO AXION")
    print("=" * 55)

    df_ventas   = extraer_ventas()
    feriados_df = construir_feriados()
    semana      = proxima_semana()

    if semana["tiene_feriado"]:
        print(f"\n⚠ Feriado próxima semana: {', '.join(semana['nombres'])}")

    df_orden = generar_orden(df_ventas, feriados_df)
    exportar_excel(df_orden, semana)

    print(f"\n{'='*55}")
    print("  Proceso completado")
    print(f"{'='*55}")
    print("\nTop 10 productos:")
    print(df_orden[["Producto", "Categoría", "Predicción",
                    "Prom 4 sem", "PEDIR"]].head(10).to_string(index=False))
