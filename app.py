from flask import Flask, render_template, request
from scipy.optimize import linprog
import numpy as np

app = Flask(__name__)

# Diccionario de valores nutricionales constantes (Proteína %, Calcio %, Fósforo %, Energía kcal/kg)
# Basado en tablas nutricionales estándar para ingredientes avícolas
NUTRIENTES = {
    # [Prot%, Ca%, P%, EM kcal/kg]
    'maiz':    {'label': 'Maíz Amarillo',    'vals': [8.5,  0.02, 0.28, 3350]},
    'afrecho': {'label': 'Afrecho de Trigo', 'vals': [16.0, 0.13, 1.17, 1700]},
    'soja':    {'label': 'Harina de Soja',   'vals': [44.0, 0.30, 0.65, 2450]},
    'sorgo':   {'label': 'Sorgo',            'vals': [10.0, 0.03, 0.30, 3200]},
    'pescado': {'label': 'Harina de Pescado','vals': [60.0, 5.00, 3.00, 2900]},
    'melaza':  {'label': 'Melaza',           'vals': [3.0,  0.90, 0.10, 2200]},
    'cascara': {'label': 'Cáscara de Huevo', 'vals': [0.0,  38.0, 0.00, 0]},
    'hueso':   {'label': 'Harina de Hueso',  'vals': [0.0,  30.0, 10.0, 0]}
}

@app.route('/', methods=['GET', 'POST'])
def index():
    resultado = None
    error = None
    inputs = {}

    if request.method == 'POST':
        try:
            # 1. Capturar costos de los ingredientes
            costos = [
                float(request.form['c_maiz']), float(request.form['c_afrecho']),
                float(request.form['c_soja']), float(request.form['c_sorgo']),
                float(request.form['c_pescado']), float(request.form['c_melaza']),
                float(request.form['c_cascara']), float(request.form['c_hueso'])
            ]
            keys = list(NUTRIENTES.keys())

            # 2. Requerimientos del usuario
            p_min = float(request.form['p_min'])
            ca_min = float(request.form['ca_min'])
            f_min = float(request.form['f_min'])
            e_min_req = float(request.form.get('e_min', 2800))
            peso_total = float(request.form['peso_total'])
            
            inputs = request.form

            # 3. Definir Bounds (Límites de Inclusión Biológicos)
            # Calculados dinámicamente según el peso total
            bounds = [
                (0.40 * peso_total, None),         # Maíz min 40%
                (0, None),                         # Afrecho
                (0, None),                         # Soja
                (0.10 * peso_total, None),         # Sorgo min 10%
                (0, 0.10 * peso_total),            # Pescado max 10%
                (0, 0.05 * peso_total),            # Melaza max 5%
                (0, 0.02 * peso_total),            # Cáscara max 2%
                (0, 0.03 * peso_total)             # Hueso max 3%
            ]

            # 4. Análisis de Prefactibilidad Nutricional
            # Calculamos qué es lo máximo y mínimo que permiten los ingredientes actuales
            analisis_factibilidad, error_pre = validar_limites_biologicos(peso_total, bounds, p_min, ca_min, f_min, e_min_req)
            if error_pre:
                error = error_pre
                return render_template('index.html', resultado=None, error=error, inputs=inputs, factibilidad=analisis_factibilidad)

            # 5. Configurar Modelo Matemático (Simplex)
            c = costos
            A_ub = [
                [-v['vals'][0]/100 for v in NUTRIENTES.values()], # Proteína
                [-v['vals'][1]/100 for v in NUTRIENTES.values()], # Calcio
                [-v['vals'][2]/100 for v in NUTRIENTES.values()], # Fósforo
                [-v['vals'][3] for v in NUTRIENTES.values()]      # Energía
            ]
            b_ub = [
                -(p_min * peso_total / 100),
                -(ca_min * peso_total / 100),
                -(f_min * peso_total / 100),
                -(e_min_req * peso_total)
            ]
            A_eq = [[1, 1, 1, 1, 1, 1, 1, 1]]
            b_eq = [peso_total]

            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

            if res.success:
                resultado = procesar_resultado(res, peso_total, p_min, ca_min, f_min, e_min_req, costos)
            elif res.status == 2:
                error = "Infactibilidad Matemática: El sistema no puede satisfacer todos los requerimientos simultáneamente."
            else:
                error = f"Error del optimizador: {res.message}"

        except ValueError:
            error = "Por favor, ingrese valores numéricos válidos en todos los campos."

    return render_template('index.html', resultado=resultado, error=error, inputs=inputs, factibilidad=analisis_factibilidad if 'analisis_factibilidad' in locals() else None)

def validar_limites_biologicos(peso, bounds, p, ca, f, e):
    """Calcula los límites máximos y mínimos posibles de cada nutriente dadas las restricciones de inclusión."""
    analisis = []
    error_msg = None
    
    # Indices: 0: Prot, 1: Ca, 2: P, 3: Ener
    for i, (nombre, req) in enumerate([('Proteína', p), ('Calcio', ca), ('Fósforo', f), ('Energía', e)]):
        coeffs = [v['vals'][i] / (100 if i < 3 else 1) for v in NUTRIENTES.values()]
        
        # Maximizamos para ver el techo
        res_max = linprog([-c for c in coeffs], A_eq=[[1]*8], b_eq=[peso], bounds=bounds, method='highs')
        val_max = (-res_max.fun / peso * 100) if i < 3 else (-res_max.fun / peso)
        
        analisis.append({'nombre': nombre, 'max': val_max, 'req': req, 'unidad': '%' if i < 3 else 'kcal/kg'})
        
        if req > val_max:
            error_msg = f"Incompatibilidad Nutricional: El nivel de {nombre} solicitado ({req}) es superior al máximo biológicamente alcanzable ({val_max:.2f}) con los ingredientes y límites actuales."
            
    return analisis, error_msg

def procesar_resultado(res, peso, p_min, ca_min, f_min, e_min, costos):
    """Genera el diccionario detallado de resultados y explicaciones."""
    logrados_abs = []
    for j in range(4):
        val = sum(v['vals'][j] / (100 if j < 3 else 1) * res.x[i] for i, v in enumerate(NUTRIENTES.values()))
        logrados_abs.append(val)

    detalles = []
    for i, key in enumerate(NUTRIENTES.keys()):
        if res.x[i] > 0.001:
            detalles.append({
                'nombre': NUTRIENTES[key]['label'],
                'cantidad': res.x[i],
                'precio': costos[i],
                'parcial': res.x[i] * costos[i],
                'porc': (res.x[i] / peso) * 100
            })

    # Generar explicación dinámica
    explicacion = "Análisis: "
    idx_soja = list(NUTRIENTES.keys()).index('soja')
    if res.x[idx_soja] / peso > 0.20:
        explicacion += "La Harina de Soja domina el aporte proteico. "
    
    # Identificar restricciones activas
    activas = []
    reqs_abs = [p_min*peso/100, ca_min*peso/100, f_min*peso/100, e_min*peso]
    nombres = ['Proteína', 'Calcio', 'Fósforo', 'Energía']
    for i in range(4):
        estado = "Activa (Límite)" if abs(logrados_abs[i] - reqs_abs[i]) < 0.01 else "Superada"
        activas.append((nombres[i], estado))

    return {
        'detalles': detalles,
        'costo_total': res.fun,
        'costo_kg': res.fun / peso,
        'activas': activas,
        'explicacion': explicacion,
        'nutricion': {
            'p': (logrados_abs[0]/peso)*100, 'ca': (logrados_abs[1]/peso)*100,
            'f': (logrados_abs[2]/peso)*100, 'e': logrados_abs[3]
        }
    }

if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)