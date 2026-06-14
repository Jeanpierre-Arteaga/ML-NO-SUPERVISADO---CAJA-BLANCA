# -*- coding: utf-8 -*-
"""
app_clustering_gui.py
=====================
INTERFAZ GRÁFICA PROFESIONAL (Tkinter/ttk) del proyecto de APRENDIZAJE NO
SUPERVISADO en SALUD con dos modelos de CAJA BLANCA: K-Means y Clustering
Jerárquico Aglomerativo.

Características de la interfaz
-----------------------------
* Tema ttk 'clam' personalizado con paleta de colores coherente y tipografía
  jerárquica (Segoe UI).
* Cabecera superior con título y subtítulo del sistema.
* Contenido organizado en tarjetas (frames) con espaciado generoso.
* BOTÓN PRINCIPAL "▶ EJECUTAR TODO EL PIPELINE": con un clic corre el flujo
  completo (cargar → preprocesar → split 80/20 → codo + silueta → grid search
  manual con CV → entrenamiento final → evaluación 20% → visualizaciones →
  comparación → módulo de predicción) y puebla automáticamente TODAS las
  pestañas. Se ejecuta en un HILO para no congelar la GUI, con barra de
  progreso y etiqueta de estado.
* Botones individuales por etapa como opción secundaria.
* Gráficos Matplotlib EMBEBIDOS (FigureCanvasTkAgg) con estilo limpio.
* Métricas en tablas ttk.Treeview.
* Pestaña de COMPARACIÓN (tabla + barras + veredicto automático).
* Pestaña de PREDICCIÓN: asigna nuevas muestras a un clúster en ambos modelos.

Ejecución
---------
Coloca este archivo en la MISMA carpeta que `clustering_core.py`.
    pip install scikit-learn scipy pandas matplotlib
    python app_clustering_gui.py
"""

import os
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.cluster.hierarchy import dendrogram, linkage

import clustering_core as cc


# ===========================================================================
# PALETA DE COLORES Y TIPOGRAFÍA
# ===========================================================================
PRIMARY      = "#4F46E5"   # índigo principal (K-Means)
PRIMARY_DARK = "#4338CA"   # índigo oscuro (cabecera/hover)
ACCENT       = "#F43F5E"   # coral/rosa (2º modelo: jerárquico)
SUCCESS      = "#059669"   # verde éxito
DANGER       = "#DC2626"   # rojo alerta
BG           = "#F3F4FB"   # fondo claro (gris índigo)
CARD         = "#FFFFFF"   # tarjetas
TEXT         = "#111827"   # texto principal
MUTED        = "#6B7280"   # texto secundario
BORDER       = "#E3E5F2"   # bordes suaves

FONT_FAMILY = "Segoe UI"
F_TITLE  = (FONT_FAMILY, 17, "bold")
F_SUB    = (FONT_FAMILY, 10)
F_CARD   = (FONT_FAMILY, 12, "bold")
F_BODY   = (FONT_FAMILY, 10)
F_SMALL  = (FONT_FAMILY, 9)
F_BTN    = (FONT_FAMILY, 11, "bold")
F_RUN    = (FONT_FAMILY, 13, "bold")
F_MONO   = ("Consolas", 9)


# ===========================================================================
# APLICACIÓN
# ===========================================================================
class AppClustering(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de Clustering No Supervisado — Salud")
        self.geometry("1240x830")
        self.configure(bg=BG)
        self.minsize(1100, 720)

        # -------- ESTADO DEL PIPELINE --------
        self.df = self.X = self.preprocesador = None
        self.num_cols, self.cat_cols, self.etiqueta = [], [], None
        self.X_train = self.X_test = None
        self.idx_train = self.idx_test = self.ref = None
        self.best_kmeans = self.best_agglo = None
        self.res_kmeans = self.res_agglo = None
        self.km_final = self.cent_agglo = None
        self.lab_train_km = self.lab_train_ag = None
        self.lab_test_km = self.lab_test_ag = None
        self.m_test_km = self.m_test_ag = None
        self.ext_km = self.ext_ag = None
        self.perfil_km = self.descr_km = None
        self.perfil_ag = self.descr_ag = None
        self.coph_agglo = self.Z_agglo = None
        self.pred_entries = {}

        self._setup_style()
        self._build_header()
        self._build_runbar()
        self._build_notebook()

    # ----------------------------------------------------------------- estilo
    def _setup_style(self):
        st = ttk.Style(self)
        st.theme_use("clam")

        st.configure("TFrame", background=BG)
        st.configure("Card.TFrame", background=CARD, relief="flat")
        st.configure("Header.TFrame", background=PRIMARY_DARK)

        st.configure("TLabel", background=BG, foreground=TEXT, font=F_BODY)
        st.configure("Card.TLabel", background=CARD, foreground=TEXT, font=F_BODY)
        st.configure("CardTitle.TLabel", background=CARD, foreground=PRIMARY,
                     font=F_CARD)
        st.configure("Muted.TLabel", background=CARD, foreground=MUTED,
                     font=F_SMALL)
        st.configure("HeaderTitle.TLabel", background=PRIMARY_DARK,
                     foreground="white", font=F_TITLE)
        st.configure("HeaderSub.TLabel", background=PRIMARY_DARK,
                     foreground="#C7D7FE", font=F_SUB)
        st.configure("Status.TLabel", background=CARD, foreground=PRIMARY_DARK,
                     font=(FONT_FAMILY, 10, "bold"))

        # Botones
        st.configure("TButton", font=F_BODY, padding=6)
        st.configure("Run.TButton", font=F_RUN, foreground="white",
                     background=SUCCESS, padding=(18, 12), borderwidth=0)
        st.map("Run.TButton",
               background=[("active", "#15803D"), ("disabled", "#9CA3AF")])
        st.configure("Step.TButton", font=F_BTN, foreground="white",
                     background=PRIMARY, padding=(10, 7), borderwidth=0)
        st.map("Step.TButton", background=[("active", PRIMARY_DARK)])
        st.configure("Ghost.TButton", font=F_BODY, foreground=PRIMARY,
                     background=CARD, padding=(8, 6))
        st.map("Ghost.TButton", background=[("active", BG)])

        # Notebook
        st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=8)
        st.configure("TNotebook.Tab", font=(FONT_FAMILY, 10, "bold"),
                     padding=(16, 9), background="#DCE3EC", foreground=MUTED)
        st.map("TNotebook.Tab",
               background=[("selected", CARD)],
               foreground=[("selected", PRIMARY)])

        # Treeview (tablas)
        st.configure("Treeview", font=F_BODY, rowheight=27,
                     background=CARD, fieldbackground=CARD, foreground=TEXT,
                     borderwidth=0)
        st.configure("Treeview.Heading", font=(FONT_FAMILY, 10, "bold"),
                     background=PRIMARY, foreground="white", relief="flat",
                     padding=6)
        st.map("Treeview.Heading", background=[("active", PRIMARY_DARK)])
        st.map("Treeview", background=[("selected", "#C7D2FE")],
               foreground=[("selected", TEXT)])

        # Barra de progreso
        st.configure("Run.Horizontal.TProgressbar", troughcolor="#DCE3EC",
                     background=SUCCESS, thickness=18, borderwidth=0)

        # Fichas de resultado de la asignación (un color por modelo)
        st.configure("ChipKM.TLabel", background=PRIMARY, foreground="white",
                     font=(FONT_FAMILY, 12, "bold"), padding=(12, 8))
        st.configure("ChipAG.TLabel", background=ACCENT, foreground="white",
                     font=(FONT_FAMILY, 12, "bold"), padding=(12, 8))
        st.configure("Interp.TLabel", background=CARD, foreground=TEXT,
                     font=F_BODY)

        # Combobox / Spinbox / Entry
        st.configure("TCombobox", padding=4)
        st.configure("TSpinbox", padding=3)
        st.configure("TEntry", padding=4)

    # ---------------------------------------------------------------- cabecera
    def _build_header(self):
        h = ttk.Frame(self, style="Header.TFrame")
        h.pack(fill="x")
        inner = ttk.Frame(h, style="Header.TFrame")
        inner.pack(fill="x", padx=22, pady=14)
        ttk.Label(inner, text="🩺  Clustering No Supervisado en Salud",
                  style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(inner,
                  text="Modelos de caja blanca: K-Means vs. Clustering "
                       "Jerárquico Aglomerativo  ·  Grid search manual + "
                       "validación cruzada por submuestreo",
                  style="HeaderSub.TLabel").pack(anchor="w", pady=(2, 0))

    # ------------------------------------------------------- barra de ejecución
    def _build_runbar(self):
        card = ttk.Frame(self, style="Card.TFrame")
        card.pack(fill="x", padx=14, pady=(12, 0))
        card.configure(padding=14)

        izq = ttk.Frame(card, style="Card.TFrame")
        izq.pack(side="left", fill="x", expand=True)

        ttk.Button(izq, text="▶  EJECUTAR TODO EL PIPELINE",
                   style="Run.TButton",
                   command=self.on_run_all).pack(side="left")
        self.btn_run = izq.winfo_children()[-1]

        ttk.Button(izq, text="📂  Cargar CSV", style="Step.TButton",
                   command=self.on_cargar).pack(side="left", padx=(12, 0))
        ttk.Button(izq, text="💾  Exportar figuras", style="Ghost.TButton",
                   command=lambda: self._async(self._exportar_figuras,
                                               "Exportando figuras…")).pack(side="left", padx=(8, 0))

        der = ttk.Frame(card, style="Card.TFrame")
        der.pack(side="right", fill="x", expand=True)
        self.lbl_status = ttk.Label(der, text="Listo. Carga un CSV o pulsa "
                                    "«Ejecutar todo».", style="Status.TLabel")
        self.lbl_status.pack(anchor="e")
        self.progress = ttk.Progressbar(der, style="Run.Horizontal.TProgressbar",
                                        mode="determinate", length=420,
                                        maximum=100)
        self.progress.pack(anchor="e", pady=(6, 0))

    # ---------------------------------------------------------------- notebook
    def _build_notebook(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=14, pady=12)
        self._tab_datos()
        self._tab_eda()
        self._tab_opt()
        self._tab_grid()
        self._tab_comp()
        self._tab_pred()
        self._tab_visual()

    # ===================== utilidades de hilo / progreso =====================
    def _ui(self, fn):
        """Marshalla una función al hilo principal de Tk (thread-safe)."""
        self.after(0, fn)

    def _progress(self, valor, texto):
        def upd():
            self.progress["value"] = valor
            self.lbl_status.config(text=texto)
        self._ui(upd)

    def _card(self, parent, titulo=None, subtitulo=None):
        """Crea una tarjeta blanca con título opcional."""
        c = ttk.Frame(parent, style="Card.TFrame")
        c.configure(padding=14)
        if titulo:
            ttk.Label(c, text=titulo, style="CardTitle.TLabel").pack(anchor="w")
        if subtitulo:
            ttk.Label(c, text=subtitulo, style="Muted.TLabel").pack(
                anchor="w", pady=(0, 6))
        return c

    def _nueva_figura(self, parent, figsize=(9, 4.1)):
        fig = Figure(figsize=figsize, dpi=100, facecolor=CARD)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    @staticmethod
    def _estilo_ejes(ax, titulo="", xlabel="", ylabel=""):
        ax.set_facecolor("#FBFCFE")
        ax.set_title(titulo, fontsize=11, fontweight="bold", color=TEXT)
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
        ax.grid(alpha=0.25, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(BORDER)
        ax.tick_params(colors=MUTED, labelsize=8)

    # ============================================================== TAB 1
    def _tab_datos(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="1 · Datos")

        top = self._card(tab, "Carga del dataset",
                         "Descarga el CSV de Kaggle y cárgalo. La ruta se elige "
                         "con el explorador; no se escribe en el código.")
        top.pack(fill="x", padx=10, pady=(10, 6))
        fila = ttk.Frame(top, style="Card.TFrame"); fila.pack(fill="x")
        ttk.Button(fila, text="📂 Cargar CSV…", style="Step.TButton",
                   command=self.on_cargar).pack(side="left")
        self.lbl_archivo = ttk.Label(fila, text="(sin archivo)",
                                     style="Muted.TLabel")
        self.lbl_archivo.pack(side="left", padx=12)

        # tabla de vista previa
        prev = self._card(tab, "Vista previa")
        prev.pack(fill="both", expand=True, padx=10, pady=6)
        cont = ttk.Frame(prev, style="Card.TFrame")
        cont.pack(fill="both", expand=True)
        self.tree_prev = ttk.Treeview(cont, show="headings", height=7)
        vsb = ttk.Scrollbar(cont, orient="vertical",
                            command=self.tree_prev.yview)
        hsb = ttk.Scrollbar(cont, orient="horizontal",
                            command=self.tree_prev.xview)
        self.tree_prev.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree_prev.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        cont.rowconfigure(0, weight=1); cont.columnconfigure(0, weight=1)

        # configuración de preprocesamiento
        cfg = self._card(tab, "Preprocesamiento y división")
        cfg.pack(fill="x", padx=10, pady=6)
        g = ttk.Frame(cfg, style="Card.TFrame"); g.pack(fill="x")
        ttk.Label(g, text="Etiqueta de referencia (no se entrena, solo ARI/NMI):",
                  style="Card.TLabel").grid(row=0, column=0, sticky="w", pady=4)
        self.cmb_etiqueta = ttk.Combobox(g, state="readonly", width=26)
        self.cmb_etiqueta.grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(g, text="Tamaño de prueba:", style="Card.TLabel").grid(
            row=0, column=2, sticky="w", padx=(20, 0))
        self.var_test = tk.DoubleVar(value=0.20)
        ttk.Spinbox(g, from_=0.10, to=0.40, increment=0.05, width=6,
                    textvariable=self.var_test).grid(row=0, column=3, padx=8)
        ttk.Label(g, text="Ceros = faltante (clic múltiple):",
                  style="Card.TLabel").grid(row=1, column=0, sticky="nw", pady=4)
        self.lst_ceros = tk.Listbox(g, selectmode="multiple", height=4,
                                    exportselection=False, width=26,
                                    bg="#F8FAFC", fg=TEXT, font=F_SMALL,
                                    relief="flat", highlightthickness=1,
                                    highlightbackground=BORDER)
        self.lst_ceros.grid(row=1, column=1, sticky="w", padx=8, pady=4)
        ttk.Button(g, text="Preprocesar + dividir 80/20", style="Ghost.TButton",
                   command=lambda: self._async(self._step_preprocesar,
                                               "Preprocesando…")).grid(
            row=1, column=2, columnspan=2, sticky="w", padx=(20, 0))

        self.txt_pre = self._text(cfg, height=6)

    # ============================================================== TAB 2 (EDA)
    def _tab_eda(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="2 · Exploración (EDA)")
        card = self._card(tab, "Análisis exploratorio de datos",
                         "Inspecciona los datos ANTES de modelar: distribuciones, "
                         "correlaciones y valores atípicos. Genera evidencias para el informe.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        bar = ttk.Frame(card, style="Card.TFrame"); bar.pack(fill="x")
        ttk.Button(bar, text="Distribuciones (histogramas)", style="Ghost.TButton",
                   command=lambda: self._async(lambda: self._step_eda("hist"),
                                               "Dibujando distribuciones…")).pack(side="left", pady=(0, 6))
        ttk.Button(bar, text="Mapa de correlaciones", style="Ghost.TButton",
                   command=lambda: self._async(lambda: self._step_eda("corr"),
                                               "Calculando correlaciones…")).pack(side="left", padx=8, pady=(0, 6))
        ttk.Button(bar, text="Outliers (boxplots)", style="Ghost.TButton",
                   command=lambda: self._async(lambda: self._step_eda("box"),
                                               "Dibujando boxplots…")).pack(side="left", pady=(0, 6))
        self.fig_eda, self.cv_eda = self._nueva_figura(card, figsize=(9, 4.3))

    def _step_eda(self, tipo):
        if self.df is None:
            raise RuntimeError("Carga un CSV primero (pestaña 1).")
        info = cc.identificar_columnas(self.df)
        et = self.cmb_etiqueta.get()
        etq = None if et in ("", "(ninguna)") else et
        num = [c for c in info["numericas"] if c != etq]
        dfn = self.df[num]

        def dibujar():
            self.fig_eda.clear()
            if tipo == "corr":
                ax = self.fig_eda.add_subplot(1, 1, 1)
                corr = cc.matriz_correlacion(self.df, num).values
                im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
                ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=90, fontsize=7)
                ax.set_yticks(range(len(num))); ax.set_yticklabels(num, fontsize=7)
                self.fig_eda.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title("Mapa de correlaciones (Pearson)", fontsize=11, fontweight="bold", color=TEXT)
            elif tipo == "box":
                ax = self.fig_eda.add_subplot(1, 1, 1)
                datos = [dfn[c].replace(0, np.nan).dropna() if c.lower() in
                         {"glucose", "bloodpressure", "skinthickness", "insulin", "bmi"}
                         else dfn[c].dropna() for c in num]
                bp = ax.boxplot(datos, labels=num, patch_artist=True)
                for caja in bp["boxes"]:
                    caja.set(facecolor=PRIMARY, alpha=0.5)
                ax.set_xticklabels(num, rotation=90, fontsize=7)
                self._estilo_ejes(ax, "Detección de valores atípicos (boxplots)", "", "Valor")
            else:  # hist
                n = len(num); ncol = 4; nrow = int(np.ceil(n / ncol))
                for i, c in enumerate(num, 1):
                    ax = self.fig_eda.add_subplot(nrow, ncol, i)
                    ax.hist(dfn[c].dropna(), bins=20, color=PRIMARY, alpha=0.75)
                    ax.set_title(c, fontsize=8, color=TEXT)
                    ax.tick_params(labelsize=6, colors=MUTED)
                    for s in ("top", "right"): ax.spines[s].set_visible(False)
            self.fig_eda.tight_layout(); self.cv_eda.draw()
        self._ui(dibujar)

    # ============================================================== TAB 3 (Optimización K)
    def _tab_opt(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="3 · Optimización de K")
        card = self._card(tab, "Método del codo y análisis de silueta",
                         "Justifican el número óptimo de clústeres K. El K "
                         "sugerido (máxima silueta) se resalta en rojo.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        bar = ttk.Frame(card, style="Card.TFrame"); bar.pack(fill="x")
        ttk.Button(bar, text="Calcular codo + silueta", style="Ghost.TButton",
                   command=lambda: self._async(self._step_opt,
                                               "Calculando codo y silueta…")
                   ).pack(side="left", pady=(0, 6))
        self.lbl_kopt = ttk.Label(bar, text="", style="CardTitle.TLabel")
        self.lbl_kopt.pack(side="left", padx=16)
        self.fig_opt, self.cv_opt = self._nueva_figura(card)

    # ============================================================== TAB 3
    def _tab_grid(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="4 · Grid Search + CV")
        card = self._card(tab, "Grid search manual con validación cruzada",
                         "Fuerza bruta sobre todas las combinaciones, evaluadas "
                         "con métricas internas bajo submuestreo (media ± "
                         "desviación). La mejor fila de cada modelo va en verde.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        bar = ttk.Frame(card, style="Card.TFrame"); bar.pack(fill="x")
        ttk.Button(bar, text="Ejecutar grid search", style="Ghost.TButton",
                   command=lambda: self._async(self._step_grid,
                                               "Grid search + CV…")).pack(
            side="left", pady=(0, 6))

        cols_km = ("K", "init", "n_init", "Silh(μ)", "Silh(σ)", "DB(μ)", "CH(μ)")
        cols_ag = ("K", "linkage", "metric", "Silh(μ)", "Silh(σ)", "DB(μ)",
                   "CH(μ)")
        ttk.Label(card, text="K-Means", style="CardTitle.TLabel").pack(
            anchor="w", pady=(6, 2))
        self.tree_gk = self._tabla(card, cols_km, height=6)
        ttk.Label(card, text="Jerárquico Aglomerativo",
                  style="CardTitle.TLabel").pack(anchor="w", pady=(8, 2))
        self.tree_ga = self._tabla(card, cols_ag, height=6)
        self.tree_gk.tag_configure("best", background="#DCFCE7")
        self.tree_ga.tag_configure("best", background="#DCFCE7")

    # ============================================================== TAB 4
    def _tab_comp(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="5 · Comparación de modelos")
        card = self._card(tab, "K-Means vs. Jerárquico",
                         "Tabla de métricas (CV y test 20%), gráfico comparativo "
                         "y veredicto automático.")
        card.pack(fill="both", expand=True, padx=10, pady=10)

        cols = ("Métrica", "K-Means", "Jerárquico", "Mejor")
        self.tree_comp = self._tabla(card, cols, height=8)
        self.tree_comp.tag_configure("km", background="#E0E7FF")
        self.tree_comp.tag_configure("ag", background="#FFE4E6")

        self.fig_comp, self.cv_comp = self._nueva_figura(card, figsize=(9, 3.2))

        ver = self._card(card, "Veredicto")
        ver.configure(style="Card.TFrame")
        ver.pack(fill="x", pady=(6, 0))
        self.txt_ver = self._text(ver, height=4)

    # ============================================================== TAB 5
    def _tab_pred(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="6 · Asignación / Segmentación")
        card = self._card(
            tab, "Segmentar una nueva muestra (asignación a un clúster)",
            "En clustering no se 'predice' una etiqueta: se ASIGNA la muestra "
            "al grupo más parecido. K-Means usa su centroide; el jerárquico, "
            "el centroide de entrenamiento más cercano.")
        card.pack(fill="both", expand=True, padx=10, pady=10)

        cuerpo = ttk.Frame(card, style="Card.TFrame")
        cuerpo.pack(fill="both", expand=True, pady=(6, 0))

        # ---------- IZQUIERDA: datos de la muestra ----------
        izq = ttk.Frame(cuerpo, style="Card.TFrame")
        izq.pack(side="left", fill="y", padx=(0, 16))
        ttk.Label(izq, text="Datos de la muestra", style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 6))
        self.frm_inputs = ttk.Frame(izq, style="Card.TFrame")
        self.frm_inputs.pack(fill="x")
        ttk.Label(self.frm_inputs,
                  text="Ejecuta primero el pipeline para generar los campos.",
                  style="Muted.TLabel").pack(anchor="w")
        bar = ttk.Frame(izq, style="Card.TFrame"); bar.pack(fill="x", pady=(10, 0))
        ttk.Button(bar, text="🎲 Fila aleatoria del test", style="Ghost.TButton",
                   command=self._pred_fila_random).pack(side="left")
        ttk.Button(bar, text="🔎 Asignar a clúster", style="Step.TButton",
                   command=self._predecir).pack(side="left", padx=8)

        # ---------- DERECHA: resultado de la asignación ----------
        der = ttk.Frame(cuerpo, style="Card.TFrame")
        der.pack(side="left", fill="both", expand=True)
        ttk.Label(der, text="Resultado de la asignación",
                  style="CardTitle.TLabel").pack(anchor="w", pady=(0, 6))

        chips = ttk.Frame(der, style="Card.TFrame"); chips.pack(fill="x")
        self.chip_km = ttk.Label(chips, text="K-Means  →  —", style="ChipKM.TLabel")
        self.chip_km.pack(side="left")
        self.chip_ag = ttk.Label(chips, text="Jerárquico  →  —",
                                 style="ChipAG.TLabel")
        self.chip_ag.pack(side="left", padx=(10, 0))

        self.lbl_interp_km = ttk.Label(der, text="", style="Interp.TLabel",
                                      wraplength=560, justify="left")
        self.lbl_interp_km.pack(anchor="w", pady=(10, 2))
        self.lbl_interp_ag = ttk.Label(der, text="", style="Interp.TLabel",
                                      wraplength=560, justify="left")
        self.lbl_interp_ag.pack(anchor="w", pady=(0, 8))

        ttk.Label(der, text="Perfil del clúster asignado (medias originales)",
                  style="Muted.TLabel").pack(anchor="w")
        cont = ttk.Frame(der, style="Card.TFrame"); cont.pack(fill="both",
                                                              expand=True)
        self.tree_res = ttk.Treeview(cont, columns=("var", "km", "ag"),
                                     show="headings", height=10)
        for c, t, w in [("var", "Variable", 200),
                        ("km", "K-Means", 150), ("ag", "Jerárquico", 150)]:
            self.tree_res.heading(c, text=t)
            self.tree_res.column(c, anchor="center", width=w, stretch=False)
        self.tree_res.column("var", anchor="w")
        vsb = ttk.Scrollbar(cont, orient="vertical", command=self.tree_res.yview)
        self.tree_res.configure(yscrollcommand=vsb.set)
        self.tree_res.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    # ============================================================== TAB 6
    def _tab_visual(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="7 · Visualizaciones")
        card = self._card(tab, "Proyección PCA, dendrograma y perfiles")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        bar = ttk.Frame(card, style="Card.TFrame"); bar.pack(fill="x")
        ttk.Button(bar, text="PCA 2D", style="Ghost.TButton",
                   command=lambda: self._async(self._step_pca, "PCA…")).pack(
            side="left", pady=(0, 6))
        ttk.Button(bar, text="Dendrograma", style="Ghost.TButton",
                   command=lambda: self._async(self._step_dendro,
                                               "Dendrograma…")).pack(
            side="left", padx=8, pady=(0, 6))
        ttk.Button(bar, text="Radar de perfiles", style="Ghost.TButton",
                   command=lambda: self._async(self._step_radar, "Radar…")).pack(
            side="left", pady=(0, 6))
        ttk.Button(bar, text="Distribución de clústeres", style="Ghost.TButton",
                   command=lambda: self._async(self._step_distribucion,
                                               "Distribución…")).pack(
            side="left", padx=8, pady=(0, 6))

        # ZONA INFERIOR (perfiles): se reserva PRIMERO y abajo, con altura fija
        # y scroll horizontal, para que nunca quede recortada por la figura.
        inferior = ttk.Frame(card, style="Card.TFrame")
        inferior.pack(side="bottom", fill="x", pady=(8, 0))
        cab = ttk.Frame(inferior, style="Card.TFrame"); cab.pack(fill="x")
        ttk.Label(cab, text="Perfil de cada clúster (variables originales) —",
                  style="CardTitle.TLabel").pack(side="left", pady=(0, 2))
        ttk.Button(cab, text="K-Means", style="Ghost.TButton",
                   command=lambda: self._mostrar_perfil("kmeans")).pack(
            side="left", padx=(8, 4))
        ttk.Button(cab, text="Jerárquico", style="Ghost.TButton",
                   command=lambda: self._mostrar_perfil("agglo")).pack(
            side="left")
        self.lbl_perfil = ttk.Label(cab, text="", style="Muted.TLabel")
        self.lbl_perfil.pack(side="left", padx=10)
        cont = ttk.Frame(inferior, style="Card.TFrame")
        cont.pack(fill="x")
        self.tree_perfil = ttk.Treeview(cont, columns=("placeholder",),
                                        show="headings", height=5)
        hsb = ttk.Scrollbar(cont, orient="horizontal",
                            command=self.tree_perfil.xview)
        self.tree_perfil.configure(xscrollcommand=hsb.set)
        self.tree_perfil.pack(side="top", fill="x")
        hsb.pack(side="top", fill="x")

        # La figura ocupa el espacio restante (arriba) sin invadir los perfiles.
        self.fig_vis, self.cv_vis = self._nueva_figura(card, figsize=(9, 3.2))

    # ------------------------------------------------------- widgets reusables
    def _tabla(self, parent, columnas, height=6):
        cont = ttk.Frame(parent, style="Card.TFrame")
        cont.pack(fill="both", expand=True)
        tv = ttk.Treeview(cont, columns=columnas, show="headings",
                          height=height)
        for c in columnas:
            tv.heading(c, text=c)
            tv.column(c, anchor="center", width=120, stretch=True)
        vsb = ttk.Scrollbar(cont, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=vsb.set)
        tv.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        return tv

    def _text(self, parent, height=6):
        t = tk.Text(parent, height=height, wrap="word", font=F_MONO,
                    bg="#F8FAFC", fg=TEXT, relief="flat", padx=10, pady=8,
                    highlightthickness=1, highlightbackground=BORDER)
        t.pack(fill="both", expand=True, pady=(6, 0))
        return t

    # ======================================================================
    # CARGA Y PREPROCESAMIENTO
    # ======================================================================
    def on_cargar(self):
        ruta = filedialog.askopenfilename(
            title="Selecciona el CSV de Kaggle",
            filetypes=[("CSV", "*.csv"), ("Todos", "*.*")])
        if not ruta:
            return
        self.df = cc.cargar_datos(ruta)
        self.lbl_archivo.config(text=os.path.basename(ruta))

        self.tree_prev.delete(*self.tree_prev.get_children())
        self.tree_prev["columns"] = list(self.df.columns)
        for c in self.df.columns:
            self.tree_prev.heading(c, text=c)
            self.tree_prev.column(c, width=95, anchor="center")
        for _, fila in self.df.head(25).iterrows():
            self.tree_prev.insert("", "end", values=list(fila))

        info = cc.identificar_columnas(self.df)
        self.cmb_etiqueta["values"] = ["(ninguna)"] + list(self.df.columns)
        self.cmb_etiqueta.set(info["etiqueta_sugerida"] or "(ninguna)")
        self.lst_ceros.delete(0, "end")
        tipicas = {"glucose", "bloodpressure", "skinthickness", "insulin", "bmi"}
        for i, c in enumerate(info["numericas"]):
            self.lst_ceros.insert("end", c)
            if c.lower() in tipicas:
                self.lst_ceros.selection_set(i)
        self.lbl_status.config(
            text=f"Cargado: {self.df.shape[0]} filas × {self.df.shape[1]} cols.")

    def _step_preprocesar(self):
        if self.df is None:
            raise RuntimeError("Carga un CSV primero.")
        et = self.cmb_etiqueta.get()
        self.etiqueta = None if et in ("", "(ninguna)") else et
        info = cc.identificar_columnas(self.df)
        self.num_cols = [c for c in info["numericas"] if c != self.etiqueta]
        self.cat_cols = [c for c in info["categoricas"] if c != self.etiqueta]
        sel = [self.lst_ceros.get(i) for i in self.lst_ceros.curselection()]
        ceros = [c for c in sel if c in self.num_cols]

        self.X = cc.preparar_X(self.df, self.num_cols, self.cat_cols, ceros)
        self.ref = (self.df[self.etiqueta].values
                    if self.etiqueta is not None else None)
        idx = np.arange(len(self.df))
        ts = float(self.var_test.get())
        estr = self.ref if self.ref is not None else None
        self.idx_train, self.idx_test = train_test_split(
            idx, test_size=ts, random_state=42, stratify=estr)
        self.preprocesador = cc.construir_preprocesador(self.num_cols,
                                                       self.cat_cols)
        self.X_train = self.preprocesador.fit_transform(self.X.iloc[self.idx_train])
        self.X_test = self.preprocesador.transform(self.X.iloc[self.idx_test])

        msg = (f"PREPROCESAMIENTO OK\n"
               f"  Features numéricas : {self.num_cols}\n"
               f"  Features categóricas: {self.cat_cols or '—'}\n"
               f"  Etiqueta referencia : {self.etiqueta or '— (no hay)'}\n"
               f"  Ceros→faltante en   : {ceros or '—'}\n"
               f"  Imputación mediana/moda · Escalado z-score (fit SOLO en train)\n"
               f"  División: {len(self.idx_train)} train / {len(self.idx_test)} "
               f"test  ·  matriz train {self.X_train.shape}\n")
        self._ui(lambda: (self.txt_pre.delete("1.0", "end"),
                          self.txt_pre.insert("1.0", msg)))

    # ======================================================================
    # ETAPAS INDIVIDUALES
    # ======================================================================
    def _step_opt(self):
        if self.X_train is None:
            raise RuntimeError("Preprocesa primero (pestaña 1).")
        ks, iner = cc.metodo_del_codo(self.X_train, 2, 10)
        _, sil = cc.curva_silueta(self.X_train, 2, 10)
        k_opt = ks[int(np.argmax(sil))]

        def dibujar():
            self.fig_opt.clear()
            ax1 = self.fig_opt.add_subplot(1, 2, 1)
            ax1.plot(ks, iner, "o-", color=PRIMARY, lw=2)
            self._estilo_ejes(ax1, "Método del codo", "K", "Inercia (WCSS)")
            ax2 = self.fig_opt.add_subplot(1, 2, 2)
            ax2.plot(ks, sil, "s-", color=SUCCESS, lw=2)
            ax2.axvline(k_opt, color=DANGER, ls="--", lw=1.6,
                        label=f"K óptimo = {k_opt}")
            self._estilo_ejes(ax2, "Análisis de silueta", "K", "Silhouette")
            ax2.legend(fontsize=8)
            self.fig_opt.tight_layout()
            self.cv_opt.draw()
            self.lbl_kopt.config(text=f"K sugerido = {k_opt}")
        self._ui(dibujar)

    def _step_grid(self):
        if self.X_train is None:
            raise RuntimeError("Preprocesa primero (pestaña 1).")
        self.res_kmeans, self.best_kmeans = cc.grid_search_manual(
            "kmeans", self.X_train, 2, 8, n_repeticiones=10)
        self.res_agglo, self.best_agglo = cc.grid_search_manual(
            "agglomerative", self.X_train, 2, 8, n_repeticiones=10)

        def llenar():
            for tv, res, campos in [
                    (self.tree_gk, self.res_kmeans, ["n_clusters", "init", "n_init"]),
                    (self.tree_ga, self.res_agglo, ["n_clusters", "linkage", "metric"])]:
                tv.delete(*tv.get_children())
                for i, f in enumerate(res[:12]):
                    vals = [f.get(c) for c in campos] + [
                        f"{f['silhouette_mean']:.3f}",
                        f"{f['silhouette_std']:.3f}",
                        f"{f['davies_bouldin_mean']:.3f}",
                        f"{f['calinski_harabasz_mean']:.0f}"]
                    tv.insert("", "end", values=vals,
                              tags=("best",) if i == 0 else ())
        self._ui(llenar)

    def _entrenar_y_evaluar(self):
        """Entrena ambos modelos finales y evalúa en el test 20%."""
        self.km_final, self.lab_train_km = cc.entrenar_final_kmeans(
            self.X_train, self.best_kmeans)
        self.lab_test_km = self.km_final.predict(self.X_test)
        self.m_test_km = cc.metricas_internas(self.X_test, self.lab_test_km)

        self.lab_train_ag, self.cent_agglo = cc.entrenar_final_agglo(
            self.X_train, self.best_agglo)
        self.lab_test_ag = cc.predecir_agglo(self.cent_agglo, self.X_test)
        self.m_test_ag = cc.metricas_internas(self.X_test, self.lab_test_ag)

        if self.ref is not None:
            ref_te = self.ref[self.idx_test]
            self.ext_km = cc.metricas_externas(self.lab_test_km, ref_te)
            self.ext_ag = cc.metricas_externas(self.lab_test_ag, ref_te)

        # Perfil e interpretación de AMBOS modelos (cada uno con sus propias
        # etiquetas de entrenamiento). Así la app describe los dos por igual.
        self.perfil_km = cc.perfil_clusters(self.X.iloc[self.idx_train],
                                            self.lab_train_km)
        self.descr_km = cc.describir_clusters(self.perfil_km)
        self.perfil_ag = cc.perfil_clusters(self.X.iloc[self.idx_train],
                                            self.lab_train_ag)
        self.descr_ag = cc.describir_clusters(self.perfil_ag)

        # Correlación cophenética: métrica de calidad exclusiva del jerárquico,
        # calculada con el linkage y la métrica de la MEJOR configuración.
        try:
            self.coph_agglo, self.Z_agglo = cc.correlacion_cophenetica(
                self.X_train,
                self.best_agglo.get("linkage", "ward"),
                self.best_agglo.get("metric", "euclidean"))
        except Exception:  # noqa: BLE001
            self.coph_agglo, self.Z_agglo = None, None

    def _poblar_comparacion(self):
        bk, ba = self.best_kmeans, self.best_agglo
        mk, ma = self.m_test_km, self.m_test_ag

        filas = [
            ("Silhouette · CV (μ)", bk["silhouette_mean"], ba["silhouette_mean"], "max"),
            ("Silhouette · CV (σ)", bk["silhouette_std"], ba["silhouette_std"], "min"),
            ("Silhouette · Test", mk["silhouette"], ma["silhouette"], "max"),
            ("Davies-Bouldin · Test", mk["davies_bouldin"], ma["davies_bouldin"], "min"),
            ("Calinski-Harabasz · Test", mk["calinski_harabasz"], ma["calinski_harabasz"], "max"),
        ]
        if self.ext_km is not None:
            filas += [("ARI · Test", self.ext_km["ARI"], self.ext_ag["ARI"], "max"),
                      ("NMI · Test", self.ext_km["NMI"], self.ext_ag["NMI"], "max")]

        self.tree_comp.delete(*self.tree_comp.get_children())

        def _fmt(x):
            if x is None or (isinstance(x, float) and np.isnan(x)):
                return "n/d"
            return f"{x:.3f}" if abs(x) < 1000 else f"{x:.1f}"

        for nombre, v_km, v_ag, crit in filas:
            nk = isinstance(v_km, float) and np.isnan(v_km)
            na = isinstance(v_ag, float) and np.isnan(v_ag)
            if nk and na:
                mejor = "—"
            elif na:
                mejor = "K-Means"
            elif nk:
                mejor = "Jerárquico"
            elif crit == "max":
                mejor = "K-Means" if v_km >= v_ag else "Jerárquico"
            else:
                mejor = "K-Means" if v_km <= v_ag else "Jerárquico"
            tag = "km" if mejor == "K-Means" else ("ag" if mejor == "Jerárquico" else "")
            self.tree_comp.insert("", "end",
                                  values=(nombre, _fmt(v_km), _fmt(v_ag), mejor),
                                  tags=(tag,))

        # Métrica exclusiva del jerárquico (K-Means no tiene dendrograma).
        if self.coph_agglo is not None:
            self.tree_comp.insert(
                "", "end",
                values=("Correlación Cophenética", "n/a",
                        f"{self.coph_agglo:.3f}", "solo jerárquico"),
                tags=("ag",))

        # gráfico de barras comparativo (3 paneles: cada métrica interna en test)
        def dibujar():
            self.fig_comp.clear()
            paneles = [("Silhouette ↑", mk["silhouette"], ma["silhouette"]),
                       ("Davies-Bouldin ↓", mk["davies_bouldin"], ma["davies_bouldin"]),
                       ("Calinski-Harabasz ↑", mk["calinski_harabasz"], ma["calinski_harabasz"])]
            for i, (tit, vkm, vag) in enumerate(paneles, 1):
                ax = self.fig_comp.add_subplot(1, 3, i)
                # NaN -> 0 para que la barra se dibuje; se anota 'n/d'.
                hkm = 0 if (vkm is None or np.isnan(vkm)) else vkm
                hag = 0 if (vag is None or np.isnan(vag)) else vag
                barras = ax.bar(["K-Means", "Jerárq."], [hkm, hag],
                                color=[PRIMARY, ACCENT], width=0.6)
                self._estilo_ejes(ax, tit, "", "")
                for b, v in zip(barras, [vkm, vag]):
                    if v is None or np.isnan(v):
                        et = "n/d"
                    else:
                        et = f"{v:.3f}" if abs(v) < 1000 else f"{v:.0f}"
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                            et, ha="center", va="bottom", fontsize=8,
                            color=TEXT, fontweight="bold")
                ax.margins(y=0.18)
            self.fig_comp.tight_layout()
            self.cv_comp.draw()
        self._ui(dibujar)

        # veredicto automático
        pkm = pag = 0
        if mk["silhouette"] >= ma["silhouette"]: pkm += 1
        else: pag += 1
        if mk["davies_bouldin"] <= ma["davies_bouldin"]: pkm += 1
        else: pag += 1
        if mk["calinski_harabasz"] >= ma["calinski_harabasz"]: pkm += 1
        else: pag += 1
        estable = ("K-Means" if bk["silhouette_std"] <= ba["silhouette_std"]
                   else "Jerárquico")
        ganador = "K-Means" if pkm >= pag else "Jerárquico"
        texto = (
            f"VEREDICTO: el modelo recomendado es {ganador} "
            f"(gana en {max(pkm, pag)} de 3 métricas internas en el test).\n"
            f"Configuración K-Means: K={bk['n_clusters']}, init={bk['init']}, "
            f"n_init={bk['n_init']}.\n"
            f"Configuración Jerárquico: K={ba['n_clusters']}, "
            f"linkage={ba['linkage']}, metric={ba['metric']}.\n"
            f"Estabilidad (menor σ en CV): {estable}. Un modelo más estable es "
            f"preferible aunque su silueta sea levemente menor, porque sus "
            f"clústeres son reproducibles y no artefactos del muestreo.")
        self._ui(lambda: (self.txt_ver.delete("1.0", "end"),
                          self.txt_ver.insert("1.0", texto)))

    def _poblar_visual(self):
        coords, var = cc.proyeccion_pca(self.X_train)

        def dibujar():
            self.fig_vis.clear()
            for i, (lab, tit) in enumerate(
                    [(self.lab_train_km, "K-Means"),
                     (self.lab_train_ag, "Jerárquico")], 1):
                ax = self.fig_vis.add_subplot(1, 2, i)
                ax.scatter(coords[:, 0], coords[:, 1], c=lab, cmap="tab10",
                           s=20, alpha=0.85, edgecolors="white", linewidths=0.4)
                self._estilo_ejes(ax, f"{tit} (PCA train)",
                                  f"PC1 ({var[0]*100:.1f}%)",
                                  f"PC2 ({var[1]*100:.1f}%)")
            self.fig_vis.tight_layout()
            self.cv_vis.draw()
        self._ui(dibujar)

        # Tabla de perfiles: por defecto K-Means (el usuario puede alternar).
        self._ui(lambda: self._mostrar_perfil("kmeans"))

    def _mostrar_perfil(self, modelo="kmeans"):
        """Rellena la tabla de perfiles con el modelo elegido (K-Means o
        jerárquico), para que AMBOS sean inspeccionables, no solo K-Means."""
        if self.perfil_km is None:
            return
        if modelo == "agglo":
            perfil = self.perfil_ag.round(2)
            nombres = cc.nombrar_clusters(self.perfil_ag)
            self.lbl_perfil.config(text="mostrando: Jerárquico")
        else:
            perfil = self.perfil_km.round(2)
            nombres = cc.nombrar_clusters(self.perfil_km)
            self.lbl_perfil.config(text="mostrando: K-Means")
        cols = ["Clúster", "Perfil"] + list(perfil.columns)
        self.tree_perfil.config(columns=cols)
        for c in cols:
            self.tree_perfil.heading(c, text=c)
            ancho = 70 if c == "Clúster" else 150 if (c == "Perfil" or "Diabetes" in c) else 105
            self.tree_perfil.column(c, anchor="center" if c != "Perfil" else "w",
                                    width=ancho, stretch=False)
        self.tree_perfil.delete(*self.tree_perfil.get_children())
        for cl, fila in perfil.iterrows():
            self.tree_perfil.insert("", "end",
                                    values=[cl, nombres.get(int(cl), "")] + list(fila))

    def _step_pca(self):
        if self.lab_train_km is None:
            raise RuntimeError("Ejecuta el pipeline o el entrenamiento primero.")
        self._poblar_visual()

    def _step_dendro(self):
        if self.X_train is None:
            raise RuntimeError("Preprocesa primero (pestaña 1).")
        metodo = (self.best_agglo.get("linkage", "ward")
                  if self.best_agglo else "ward")
        metric = (self.best_agglo.get("metric", "euclidean")
                  if self.best_agglo else "euclidean")
        # Reutiliza Z y la cophenética ya calculadas; si no, las calcula ahora
        # de forma consistente con el linkage y la métrica de la mejor config.
        if self.Z_agglo is not None and self.coph_agglo is not None:
            Z, coef = self.Z_agglo, self.coph_agglo
        else:
            coef, Z = cc.correlacion_cophenetica(self.X_train, metodo, metric)

        def dibujar():
            self.fig_vis.clear()
            ax = self.fig_vis.add_subplot(1, 1, 1)
            dendrogram(Z, truncate_mode="lastp", p=25, ax=ax, leaf_rotation=90,
                       color_threshold=0.7 * np.max(Z[:, 2]))
            self._estilo_ejes(
                ax,
                f"Dendrograma (linkage='{metodo}')  ·  "
                f"Correlación cophenética = {coef:.3f}",
                "Muestras agrupadas", "Distancia de fusión")
            self.fig_vis.tight_layout()
            self.cv_vis.draw()
        self._ui(dibujar)

    def _step_radar(self):
        """Radar comparativo de los perfiles de los clústeres de K-Means
        (variables normalizadas 0-1 para verlas en una escala común)."""
        if self.perfil_km is None:
            raise RuntimeError("Ejecuta el pipeline primero.")
        feats, radar = cc.datos_radar(self.perfil_km)
        nombres = cc.nombrar_clusters(self.perfil_km)
        ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist()
        ang += ang[:1]
        colores = ["#4F46E5", "#F43F5E", "#059669", "#D97706", "#7C3AED", "#0891B2"]

        def dibujar():
            self.fig_vis.clear()
            ax = self.fig_vis.add_subplot(1, 1, 1, polar=True)
            for i, (cl, vals) in enumerate(radar.items()):
                v = vals + vals[:1]
                col = colores[i % len(colores)]
                ax.plot(ang, v, color=col, lw=2, label=f"C{cl}: {nombres.get(cl, '')}")
                ax.fill(ang, v, color=col, alpha=0.12)
            ax.set_xticks(ang[:-1]); ax.set_xticklabels(feats, fontsize=7, color=TEXT)
            ax.set_yticklabels([]); ax.set_title("Radar de perfiles de clústeres (K-Means)",
                                                 fontsize=11, fontweight="bold", color=TEXT, pad=18)
            ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=7)
            self.fig_vis.tight_layout(); self.cv_vis.draw()
        self._ui(dibujar)

    def _step_distribucion(self):
        """Cuántos pacientes hay en cada clúster (K-Means y jerárquico)."""
        if self.perfil_km is None:
            raise RuntimeError("Ejecuta el pipeline primero.")
        nk = cc.nombrar_clusters(self.perfil_km)
        na = cc.nombrar_clusters(self.perfil_ag)

        def dibujar():
            self.fig_vis.clear()
            for i, (perfil, nombres, tit, col) in enumerate([
                    (self.perfil_km, nk, "K-Means", PRIMARY),
                    (self.perfil_ag, na, "Jerárquico", ACCENT)], 1):
                ax = self.fig_vis.add_subplot(1, 2, i)
                cls = list(perfil.index)
                tam = [int(perfil.loc[c, "n_pacientes"]) for c in cls]
                etiquetas = [f"C{c}\n{nombres.get(int(c), '')}" for c in cls]
                barras = ax.bar(range(len(cls)), tam, color=col, alpha=0.85, width=0.6)
                ax.set_xticks(range(len(cls))); ax.set_xticklabels(etiquetas, fontsize=7)
                for b, t in zip(barras, tam):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), str(t),
                            ha="center", va="bottom", fontsize=8, fontweight="bold", color=TEXT)
                self._estilo_ejes(ax, f"Distribución de clústeres · {tit}", "", "N.º pacientes")
                ax.margins(y=0.18)
            self.fig_vis.tight_layout(); self.cv_vis.draw()
        self._ui(dibujar)

    # ======================================================================
    # ASIGNACIÓN DE NUEVA MUESTRA (con sliders)
    # ======================================================================
    def _exportar_figuras(self):
        """Genera y guarda las figuras clave en ./figuras/ para el informe."""
        if self.perfil_km is None or self.X_train is None:
            raise RuntimeError("Ejecuta el pipeline primero.")
        import os as _os
        carpeta = _os.path.join(_os.getcwd(), "figuras")
        _os.makedirs(carpeta, exist_ok=True)

        def guardar(fig, nombre):
            fig.savefig(_os.path.join(carpeta, nombre), dpi=130, bbox_inches="tight",
                        facecolor="white")

        # 1) Codo + silueta
        ks, iner = cc.metodo_del_codo(self.X_train, 2, 10)
        _, sil = cc.curva_silueta(self.X_train, 2, 10)
        f1 = Figure(figsize=(9, 3.8), facecolor="white")
        a = f1.add_subplot(1, 2, 1); a.plot(ks, iner, "o-", color=PRIMARY, lw=2)
        self._estilo_ejes(a, "Método del codo", "K", "Inercia")
        b = f1.add_subplot(1, 2, 2); b.plot(ks, sil, "s-", color=SUCCESS, lw=2)
        self._estilo_ejes(b, "Análisis de silueta", "K", "Silhouette")
        f1.tight_layout(); guardar(f1, "fig1_codo_silueta.png")

        # 2) Comparación (barras)
        mk, ma = self.m_test_km, self.m_test_ag
        f2 = Figure(figsize=(9, 3.2), facecolor="white")
        for i, (tit, vk, vg) in enumerate([("Silhouette ↑", mk["silhouette"], ma["silhouette"]),
                ("Davies-Bouldin ↓", mk["davies_bouldin"], ma["davies_bouldin"]),
                ("Calinski-Harabasz ↑", mk["calinski_harabasz"], ma["calinski_harabasz"])], 1):
            ax = f2.add_subplot(1, 3, i)
            ax.bar(["K-Means", "Jerárq."], [vk, vg], color=[PRIMARY, ACCENT], width=0.6)
            self._estilo_ejes(ax, tit, "", "")
        f2.tight_layout(); guardar(f2, "fig2_comparacion.png")

        # 3) PCA
        coords, var = cc.proyeccion_pca(self.X_train)
        f3 = Figure(figsize=(9, 4), facecolor="white")
        for i, (lab, tit) in enumerate([(self.lab_train_km, "K-Means"),
                                        (self.lab_train_ag, "Jerárquico")], 1):
            ax = f3.add_subplot(1, 2, i)
            ax.scatter(coords[:, 0], coords[:, 1], c=lab, cmap="tab10", s=16, alpha=0.85)
            self._estilo_ejes(ax, f"{tit} (PCA)", f"PC1 ({var[0]*100:.1f}%)", f"PC2 ({var[1]*100:.1f}%)")
        f3.tight_layout(); guardar(f3, "fig3_pca.png")

        # 4) Dendrograma
        if self.Z_agglo is not None:
            f4 = Figure(figsize=(9, 3.6), facecolor="white")
            ax = f4.add_subplot(1, 1, 1)
            dendrogram(self.Z_agglo, truncate_mode="lastp", p=25, ax=ax, leaf_rotation=90)
            self._estilo_ejes(ax, f"Dendrograma (cophenética={self.coph_agglo:.3f})",
                              "Muestras", "Distancia")
            f4.tight_layout(); guardar(f4, "fig4_dendrograma.png")

        # 5) Radar
        feats, radar = cc.datos_radar(self.perfil_km)
        nombres = cc.nombrar_clusters(self.perfil_km)
        ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist(); ang += ang[:1]
        colores = ["#4F46E5", "#F43F5E", "#059669", "#D97706", "#7C3AED", "#0891B2"]
        f5 = Figure(figsize=(6.5, 5), facecolor="white"); ax = f5.add_subplot(1, 1, 1, polar=True)
        for i, (cl, vals) in enumerate(radar.items()):
            v = vals + vals[:1]; col = colores[i % len(colores)]
            ax.plot(ang, v, color=col, lw=2, label=f"C{cl}: {nombres.get(cl, '')}"); ax.fill(ang, v, color=col, alpha=0.12)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels(feats, fontsize=7); ax.set_yticklabels([])
        ax.set_title("Radar de perfiles (K-Means)", fontweight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=7)
        f5.tight_layout(); guardar(f5, "fig5_radar.png")

        self._ui(lambda: messagebox.showinfo(
            "Figuras exportadas", f"Se guardaron las figuras en:\n{carpeta}"))

    def _construir_inputs_prediccion(self):
        for w in self.frm_inputs.winfo_children():
            w.destroy()
        self.pred_entries = {}
        self.pred_rangos = {}
        self.pred_lbls = {}
        for col in self.num_cols + self.cat_cols:
            celda = ttk.Frame(self.frm_inputs, style="Card.TFrame")
            celda.pack(fill="x", pady=3)
            ttk.Label(celda, text=col, style="Card.TLabel", width=22,
                      anchor="w").pack(side="left")
            if col in self.cat_cols:
                vals = sorted(self.df[col].dropna().astype(str).unique().tolist())
                w = ttk.Combobox(celda, values=vals, width=12, state="readonly")
                if vals:
                    w.set(vals[0])
                w.pack(side="left")
                self.pred_entries[col] = w
            else:
                # Slider con el rango real de la variable + etiqueta del valor.
                serie = pd.to_numeric(self.df[col], errors="coerce").dropna()
                lo, hi = float(serie.min()), float(serie.max())
                if hi <= lo:
                    hi = lo + 1.0
                val = tk.DoubleVar(value=float(serie.median()))
                lbl = ttk.Label(celda, text=f"{val.get():.1f}", style="Card.TLabel", width=7)
                s = ttk.Scale(celda, from_=lo, to=hi, orient="horizontal", length=150,
                              variable=val,
                              command=lambda v, l=lbl: l.config(text=f"{float(v):.1f}"))
                s.pack(side="left"); lbl.pack(side="left", padx=(6, 0))
                self.pred_entries[col] = val
                self.pred_rangos[col] = (lo, hi)
                self.pred_lbls[col] = lbl

    def _pred_fila_random(self):
        if not self.pred_entries or self.idx_test is None:
            messagebox.showinfo("Predicción",
                                "Ejecuta primero el pipeline.")
            return
        idx = int(np.random.choice(self.idx_test))
        fila = self.df.iloc[idx]
        for col, w in self.pred_entries.items():
            val = fila[col]
            if isinstance(w, ttk.Combobox):
                w.set(str(val))
            else:  # tk.DoubleVar asociada a un slider
                if not pd.isna(val):
                    lo, hi = self.pred_rangos.get(col, (None, None))
                    v = float(val)
                    if lo is not None:
                        v = min(max(v, lo), hi)
                    w.set(v)
                    if col in self.pred_lbls:
                        self.pred_lbls[col].config(text=f"{v:.1f}")
        self.lbl_status.config(text=f"Cargada fila de prueba #{idx}.")

    def _predecir(self):
        if not self.pred_entries or self.km_final is None:
            messagebox.showinfo("Predicción", "Ejecuta primero el pipeline.")
            return
        data = {}
        for col, w in self.pred_entries.items():
            if col in self.cat_cols:
                val = w.get().strip()
                data[col] = [val if val else np.nan]
            else:  # tk.DoubleVar del slider
                data[col] = [float(w.get())]
        muestra = pd.DataFrame(data)[self.num_cols + self.cat_cols]
        xs = self.preprocesador.transform(muestra)
        c_km = int(cc.predecir_kmeans(self.km_final, xs[0])[0])
        c_ag = int(cc.predecir_agglo(self.cent_agglo, xs[0])[0])

        perfil_km = self.perfil_km.round(2)
        perfil_ag = self.perfil_ag.round(2)

        # Fichas de resultado (una por modelo) con nombre semántico.
        nk = cc.nombrar_clusters(self.perfil_km)
        na = cc.nombrar_clusters(self.perfil_ag)
        self.chip_km.config(text=f"K-Means  →  C{c_km}  ({nk.get(c_km, '')})")
        self.chip_ag.config(text=f"Jerárquico  →  C{c_ag}  ({na.get(c_ag, '')})")

        # Interpretaciones legibles de cada clúster asignado.
        self.lbl_interp_km.config(
            text=f"• K-Means (clúster {c_km}): {self.descr_km.get(c_km, '—')}")
        self.lbl_interp_ag.config(
            text=f"• Jerárquico (clúster {c_ag}): {self.descr_ag.get(c_ag, '—')}")

        # Tabla comparativa: media de cada variable en el clúster asignado por
        # cada modelo (los números de clúster NO son comparables; el perfil sí).
        self.tree_res.heading("km", text=f"K-Means · C{c_km}")
        self.tree_res.heading("ag", text=f"Jerárquico · C{c_ag}")
        self.tree_res.delete(*self.tree_res.get_children())
        variables = list(perfil_km.columns)
        for var in variables:
            v_km = perfil_km.loc[c_km, var] if c_km in perfil_km.index else "—"
            v_ag = perfil_ag.loc[c_ag, var] if c_ag in perfil_ag.index else "—"
            self.tree_res.insert("", "end", values=(var, v_km, v_ag))

    # ======================================================================
    # ORQUESTACIÓN: PIPELINE COMPLETO Y EJECUCIÓN ASÍNCRONA
    # ======================================================================
    def _async(self, funcion, mensaje):
        """Ejecuta una etapa individual en un hilo con manejo de errores."""
        def worker():
            try:
                self._progress(self.progress["value"], mensaje)
                funcion()
                self._progress(self.progress["value"], "Listo ✓")
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._ui(lambda: messagebox.showerror(
                    "Error", f"{type(e).__name__}: {e}"))
                self._progress(0, "Error (ver consola).")
        threading.Thread(target=worker, daemon=True).start()

    def on_run_all(self):
        """Botón principal: ejecuta TODO el pipeline con un solo clic."""
        if self.df is None:
            self.on_cargar()
            if self.df is None:
                return
        self.btn_run.config(state="disabled")
        threading.Thread(target=self._pipeline_worker, daemon=True).start()

    def _pipeline_worker(self):
        try:
            self._progress(5, "Preprocesando y dividiendo 80/20…")
            self._step_preprocesar()

            self._progress(20, "Método del codo + análisis de silueta…")
            self._step_opt()

            self._progress(40, "Grid search manual + validación cruzada…")
            self._step_grid()

            self._progress(70, "Entrenando modelos finales y evaluando test…")
            self._entrenar_y_evaluar()

            self._progress(85, "Generando comparación de modelos…")
            self._poblar_comparacion()

            self._progress(92, "Generando visualizaciones y perfiles…")
            self._poblar_visual()

            self._progress(97, "Preparando módulo de predicción…")
            self._ui(self._construir_inputs_prediccion)
            self._ui(self._pred_fila_random)

            self._progress(100, "Pipeline completo ✓  Revisa todas las pestañas.")
            self._ui(lambda: self.nb.select(4))  # mostrar comparación
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._ui(lambda: messagebox.showerror(
                "Error en el pipeline", f"{type(e).__name__}: {e}"))
            self._progress(0, "Error (ver consola).")
        finally:
            self._ui(lambda: self.btn_run.config(state="normal"))


if __name__ == "__main__":
    AppClustering().mainloop()