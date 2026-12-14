import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import math
import time
from collections import defaultdict
from itertools import combinations
import argparse

import sys
import os


class NodoFP:
    def __init__(self, item, conteo, padre):
        self.item = item
        self.conteo = conteo
        self.padre = padre
        self.hijos = {}
        self.enlace = None


def _insertar_camino(items_ordenados, nodo_actual, header_table, colas, conteo=1):
    for item in items_ordenados:
        if item in nodo_actual.hijos:
            nodo_actual.hijos[item].conteo += conteo
        else:
            nuevo_nodo = NodoFP(item, conteo, nodo_actual)
            nodo_actual.hijos[item] = nuevo_nodo

            if header_table[item][1] is None:
                header_table[item][1] = nuevo_nodo
                colas[item] = nuevo_nodo
            else:
                colas[item].enlace = nuevo_nodo
                colas[item] = nuevo_nodo

        nodo_actual = nodo_actual.hijos[item]


def _construir_arbol_condicional(base_condicional, min_count):
    frecuencias = defaultdict(int)
    for camino, conteo in base_condicional:
        for item in camino:
            frecuencias[item] += conteo

    frecuencias = {it: cnt for it, cnt in frecuencias.items() if cnt >= min_count}
    if not frecuencias:
        return None, None

    header_table = {it: [cnt, None] for it, cnt in frecuencias.items()}
    colas = {}
    raiz = NodoFP(None, 0, None)

    for camino, conteo in base_condicional:
        items_filtrados = [it for it in camino if it in frecuencias]
        if items_filtrados:
            items_ordenados = sorted(items_filtrados, key=lambda x: (-frecuencias[x], str(x)))
            _insertar_camino(items_ordenados, raiz, header_table, colas, conteo)

    return raiz, header_table


def _minar_arbol(header_table, min_count, prefijo, frecuentes, n_transacciones):

    items_ordenados = sorted(header_table.items(), key=lambda x: (x[1][0], str(x[0])))

    for item, (sop_conteo, nodo_actual) in items_ordenados:
        nuevo_itemset = prefijo | frozenset([item])
        frecuentes[nuevo_itemset] = sop_conteo / n_transacciones

        base_condicional = []
        while nodo_actual is not None:
            camino = []
            padre = nodo_actual.padre
            while padre is not None and padre.item is not None:
                camino.append(padre.item)
                padre = padre.padre

            if camino:
                base_condicional.append((camino[::-1], nodo_actual.conteo))

            nodo_actual = nodo_actual.enlace

        _, header_cond = _construir_arbol_condicional(base_condicional, min_count)
        if header_cond:
            _minar_arbol(header_cond, min_count, nuevo_itemset, frecuentes, n_transacciones)


def fp_growth_itemsets_frecuentes(transacciones, min_support):
    txs = [set(t) for t in transacciones]
    n = len(txs)
    if n == 0:
        return {}

    min_count = max(1, math.ceil(min_support * n))

    # LECTURA 1: contar frecuencias de cada ítem
    frecuencias = defaultdict(int)
    for t in txs:
        for item in t:
            frecuencias[item] += 1

    frecuencias = {it: cnt for it, cnt in frecuencias.items() if cnt >= min_count}
    if not frecuencias:
        return {}

    header_table = {it: [cnt, None] for it, cnt in frecuencias.items()}
    colas = {}
    raiz = NodoFP(None, 0, None)

    # LECTURA 2: ordenar ítems por frecuencia descendente e insertar en el FP-tree
    for t in txs:
        items_filtrados = [it for it in t if it in frecuencias]
        if items_filtrados:
            items_ordenados = sorted(items_filtrados, key=lambda x: (-frecuencias[x], str(x)))
            _insertar_camino(items_ordenados, raiz, header_table, colas, conteo=1)

    # Minería recursiva
    frecuentes = {}
    _minar_arbol(header_table, min_count, frozenset(), frecuentes, n)

    return frecuentes